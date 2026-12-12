"""Task 1 - teleoperation session: episode management and the control loop.

The provided viewer shell (:mod:`magni_il.teleop.viewer`) calls the methods of
:class:`TeleopSession` (interface: :mod:`magni_il.teleop.session_api`); the
session decides what every key does, drives the robot, captures synchronised
frames and tells the recorder when to start, save or discard an episode.
Because it never touches the viewer, it can be run and checked headless.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import TeleopConfig
from ..data.frames import make_frame
from ..data.instructions import InstructionSampler
from ..data.recorder import DemoRecorder
from ..data.schema import OUTCOME_STOPPED, OUTCOME_SUCCESS, OUTCOME_COLLISION, OUTCOME_TIMEOUT
from ..sim.env import MagniNavEnv, PrivilegedState, StepResult
from .controller import TeleopController
from .keys import DRIVE_COMMANDS, Command
from .session_api import EpisodeState, SessionStatus


class TeleopSession:
    """Episode life cycle + control loop of the teleoperation tool.

    Parameters
    ----------
    env, controller, recorder, instructions:
        Environment (with camera), key -> velocity controller, dataset recorder
        and instruction sampler.
    split, start_index, start_variant:
        First scenario: ``env.generator.generate(split, start_index, start_variant)``.
        ``split`` must be a recordable split (``env.cfg.splits[split].recordable``),
        otherwise ``ValueError`` - demonstrations may only come from training layouts.
    operator:
        Name stored with every episode.
    cfg:
        ``save_failures``, ``min_frames`` and ``trim_idle_start`` are used here.

    Starting: every new episode (or restart) begins in a ready state. The robot is placed
    in the scene, its controls are reset to stand still, and a new instruction is chosen
    for the goal.

    Keys:
    * Driving keys always go to the robot, except after the episode has ended (then they
    are ignored and a message explains why).
    * Start recording: starts a recording while ready. Ignored, with a message, if a
    recording is already running or the episode has ended.
    * Stop recording: saves the recording so far as "stopped", and the episode carries on.
    * Discard recording: throws away the current recording.
    * Reset, next scenario, or new start: throws away any running recording, then begins
    the episode again (same scene, the next scene, or a new start position).

    Each step of the simulation:
    * The robot drives according to the controls.
    * While recording, the current view, laser readings, instruction and what the robot
    actually did are saved. Optionally, leading moments when the robot has not moved yet
    are skipped.
    * When the episode ends (goal reached, collision, or timeout), the recording is saved
    with that result.

    Saving: a recording is kept only if it is long enough. Failed attempts (collisions and
    timeouts) are kept only if the settings allow it. Every decision is shown as a message.

    Closing the session throws away any running recording and closes the recorder.
    The messages shown on screen are kept in a running list.
    """

    def __init__(self, env: MagniNavEnv, controller: TeleopController, recorder: DemoRecorder,
                 instructions: InstructionSampler, *, split: str = "train", start_index: int = 0,
                 start_variant: int = 0, operator: str = "", cfg: TeleopConfig | None = None) -> None:
        self.env = env
        self.controller = controller
        self.recorder = recorder
        self.instructions = instructions
        self.cfg = cfg or TeleopConfig()
        self.split = split
        self.index = int(start_index)
        self.variant = int(start_variant)
        self.operator = operator
        self.state = EpisodeState.READY
        self.instruction = ""
        self.messages: list[str] = []
        self.episodes_saved = 0
        # TODO(student): validate the split, initialise the bookkeeping
        if split not in env.cfg.splits:
            raise ValueError(f"unknown split {split}")
        if not env.cfg.splits[split].recordable:
            raise ValueError(f"split {split} is not recordable")

        self._last_executed = np.zeros(2, dtype=np.float32)
        self._moved = False

    # metadata
    def episode_metadata(self) -> dict[str, Any]:
        """Metadata of the current episode for ``recorder.start_episode`` (provided).

        Contains every sidecar key that the recorder does not fill in itself.
        """
        sc = self.env.scenario
        return {
            "split": sc.split, "scenario_index": sc.index, "variant": sc.variant, "layout_id": sc.layout_id,
            "scenario": sc.to_dict(), "instruction": self.instruction, "operator": self.operator,
            "synthetic": False, "sensors": self.env.cfg.sensor_settings(),
            "env_task_fingerprint": self.env.cfg.task_fingerprint(), "control_hz": self.env.control_hz,
            "recording_started_at": self.env.time, "teleop": self.cfg.to_dict(),
        }

    def log(self, text: str) -> None:
        self.messages.append(text)

    # episodes
    def start(self) -> None:
        # TODO(student): load the first scenario
        self._begin_episode()

    # you may add helper methods here
    def _begin_episode(self) -> None:
        self.env.reset(split=self.split, index=self.index, variant=self.variant)
        self.controller.reset()
        self.instruction = self.instructions.sample(self.env.scenario)
        self.state = EpisodeState.READY
        self._last_executed = np.zeros(2, dtype=np.float32)
        self.log(f"{self.env.scenario.scenario_id}: {self.instruction}")

    def _discard_recording(self) -> None:
        if self.state == EpisodeState.RECORDING:
            n = self.recorder.discard_episode()
            self.log(f"recording discarded ({n} frames)")

    def _finish_recording(self, outcome: str) -> None:
        n_frames = self.recorder.num_frames
        if n_frames < self.cfg.min_frames:
            self.recorder.discard_episode()
            self.log(f"recording discarded: only {n_frames} frames (< {self.cfg.min_frames})")
        elif outcome in (OUTCOME_COLLISION, OUTCOME_TIMEOUT) and not self.cfg.save_failures:
            self.recorder.discard_episode()
            self.log(f"recording discarded: {outcome} (save_failures is off)")
        else:
            idx = self.recorder.save_episode(outcome)
            self.episodes_saved += 1
            self.log(f"episode {idx} saved: {outcome}, {n_frames} frames")

    def on_command(self, command: Command) -> None:
        # TODO(student): dispatch one command
        if command in DRIVE_COMMANDS:
            if self.state == EpisodeState.ENDED:
                self.log("episode ended - press Backspace, Enter or 9")
                return
            self.controller.handle(command)
            return

        if command == Command.RESET_EPISODE:
            self._discard_recording()
            self._begin_episode()
            return
        if command == Command.NEXT_SCENARIO:
            self._discard_recording()
            self.index += 1
            self.variant = 0
            self._begin_episode()
            return
        if command == Command.NEW_START:
            self._discard_recording()
            self.variant += 1
            self._begin_episode()
            return

        # records
        if command == Command.RECORD_START:
            if self.state != EpisodeState.READY:
                self.log(f"cannot start recording while {self.state.value}")
                return
            self.recorder.start_episode(self.episode_metadata())
            self._moved = not self.cfg.trim_idle_start
            self.state = EpisodeState.RECORDING
            self.log("recording started")
            return

        if command == Command.RECORD_STOP:
            if self.state != EpisodeState.RECORDING:
                self.log("not recording")
                return
            self._finish_recording(OUTCOME_STOPPED)
            self.state = EpisodeState.READY
            return

        if command == Command.RECORD_DISCARD:
            if self.state != EpisodeState.RECORDING:
                self.log("not recording")
                return
            self._discard_recording()
            self.state = EpisodeState.READY
            return

    def tick(self) -> StepResult | None:
        # TODO(student): one control step (observe, act, record, detect the end)
        if self.state == EpisodeState.ENDED:
            return None

        if self.env.external_reset_detected():
            self.on_command(Command.RESET_EPISODE)
            return None

        raw = self.env.last_observation
        pose = self.env.pose()

        action = self.controller.command()
        result = self.env.step(action)
        executed = result.info["executed_action"]
        self._last_executed = np.asarray(executed, dtype=np.float32)

        if self.state == EpisodeState.RECORDING:
            if not self._moved and np.any(action != 0):
                self._moved = True
            if self._moved:
                frame = make_frame(raw, executed, self.instruction)
                self.recorder.add_frame(frame, sim_time=raw.t, pose=pose)

        if result.done:
            outcome = result.outcome.value          # "success" / "collision" / "timeout"
            if self.state == EpisodeState.RECORDING:
                self._finish_recording(outcome)
            self.state = EpisodeState.ENDED
            self.log(f"episode ended: {result.outcome.value}")

        return result

    def status(self) -> SessionStatus:
        # TODO(student): snapshot for the HUD
        sc = self.env.scenario
        return SessionStatus(
            state=self.state,
            scenario_id=sc.scenario_id,
            instruction=self.instruction,
            time=self.env.time,
            time_limit=sc.time_limit,
            setpoint=self.controller.setpoint,
            executed=self._last_executed.copy(),
            frames=self.recorder.num_frames,
            episodes_saved=self.episodes_saved,
            outcome=self.env.outcome.value if self.state == EpisodeState.ENDED else None,
            messages=list(self.messages),
            image=self.env.last_observation.image,
        )

    def close(self) -> None:
        # TODO(student): discard an unsaved recording, finalise the dataset

        print("session.close() called", flush=True)
        self._discard_recording()
        self.recorder.finalize()
        print("dataset finalized", flush=True)
