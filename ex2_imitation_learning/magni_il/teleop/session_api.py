"""Interface between the provided viewer shell and your teleoperation session (Task 1).

The viewer shell (:mod:`magni_il.teleop.viewer`) owns the window, the keyboard,
the drawing and the real-time pacing. Everything that decides *what happens*
lives in your :class:`~magni_il.teleop.session.TeleopSession`, which the shell
drives through the four methods of :class:`TeleopSessionProtocol`:

==================  =================================================================
shell calls         when
==================  =================================================================
``start()``         once, before the window opens
``on_command(c)``   for every key press that maps to a :class:`~magni_il.teleop.keys.Command`
``tick()``          once per control period (``1 / control_hz`` s of simulated time)
``status()``        once per drawn frame, to fill the heads-up display
``close()``         once, when the window is closed
==================  =================================================================

The shell also reads ``session.env`` (the :class:`~magni_il.sim.MagniNavEnv`) to
draw the LiDAR beams and the robot's trail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

import numpy as np

from ..sim.env import MagniNavEnv, StepResult
from .keys import Command


class EpisodeState(str, Enum):
    """Life cycle of one episode in the teleoperation tool.

    * ``READY``: the episode runs (the robot can be driven), nothing is recorded;
    * ``RECORDING``: the episode runs and every control step is recorded;
    * ``ENDED``: the episode is over (goal reached, collision or time limit);
      the robot does not move until the operator restarts or changes the scenario.
    """

    READY = "ready"
    RECORDING = "recording"
    ENDED = "ended"


@dataclass
class SessionStatus:
    """Snapshot of the session for the heads-up display (all fields are display-only)."""

    state: EpisodeState
    scenario_id: str
    instruction: str
    time: float  # simulated time of the episode (s)
    time_limit: float
    setpoint: np.ndarray  # the operator's current [v, w] set-point
    executed: np.ndarray  # the [v, w] command executed in the last control step
    frames: int = 0  # frames in the current recording (0 when not recording)
    episodes_saved: int = 0  # episodes written to the dataset during this session
    outcome: str | None = None  # outcome of the episode once it has ENDED
    messages: list[str] = field(default_factory=list)  # newest last, shown for a few seconds
    image: np.ndarray | None = None  # camera image of the current observation (for the preview)


@runtime_checkable
class TeleopSessionProtocol(Protocol):
    env: MagniNavEnv

    def start(self) -> None: ...

    def on_command(self, command: Command) -> None: ...

    def tick(self) -> StepResult | None: ...

    def status(self) -> SessionStatus: ...

    def close(self) -> None: ...
