"""Interactive MuJoCo-viewer shell for teleoperation (provided infrastructure).

The shell owns everything that is specific to the MuJoCo passive viewer -
window, keyboard events, heads-up display, scene decorations, the camera
preview and real-time pacing - and delegates every decision to a teleoperation
session (your :class:`~magni_il.teleop.session.TeleopSession`, see
:mod:`magni_il.teleop.session_api`).

Loop (main thread, once per control period):

1. drain the key presses queued by the viewer thread and pass each mapped
   :class:`~magni_il.teleop.keys.Command` to ``session.on_command``; then let
   every extra input device (``inputs``, e.g. a gamepad) send its commands;
2. if the viewer itself reset the simulation (Backspace / *Reset* button),
   tell the session to restart the episode;
3. ``session.tick()`` - one control step of simulated time;
4. draw LiDAR beams, trail and robot status, the HUD and the camera preview,
   ``viewer.sync()``, then sleep to keep (scaled) real time.

macOS: run the tool with ``mjpython`` (installed with the ``mujoco`` package).
"""
from __future__ import annotations

import queue
import time
from typing import Any, Sequence

import mujoco
import numpy as np

from ..utils.platform import ensure_viewer_supported
from .keys import Command, KeyMap
from .overlay import SceneOverlay
from .session_api import EpisodeState, SessionStatus, TeleopSessionProtocol

FONT = mujoco.mjtFontScale.mjFONTSCALE_150
FONT_SMALL = mujoco.mjtFontScale.mjFONTSCALE_100
MAX_DRAWN_BEAMS = 180
MESSAGE_SECONDS = 6.0


class TeleopViewer:
    """Runs a teleoperation session in the MuJoCo passive viewer."""

    tool_name = "teleop"

    def __init__(self, session: TeleopSessionProtocol, keymap: KeyMap | None = None, *,
                 realtime_factor: float = 1.0, camera: str = "chase", show_beams: bool = True,
                 camera_preview: bool = True, preview_scale: float = 1.5, inputs: Sequence[Any] = ()) -> None:
        if not isinstance(session, TeleopSessionProtocol):
            raise TypeError("session must implement start/on_command/tick/status/close and have .env")
        self.session = session
        self.env = session.env
        self.keymap = keymap or KeyMap.teleop()
        self.realtime_factor = max(0.05, float(realtime_factor))
        self.camera_mode = camera
        self.show_beams = show_beams
        self.camera_preview = camera_preview
        self.preview_scale = float(preview_scale)
        self.overlay = SceneOverlay()
        # extra input devices: poll(status_fn, send), take_notes(), help_lines(), close()
        self.inputs = list(inputs)
        self._keys: "queue.SimpleQueue[int]" = queue.SimpleQueue()
        self._messages: list[tuple[float, str]] = []
        self._seen_messages = 0
        self._last_scenario: str | None = None

    # input
    def _key_callback(self, keycode: int) -> None:  # runs on the viewer thread
        self._keys.put(int(keycode))

    def _drain_keys(self) -> None:
        while True:
            try:
                code = self._keys.get_nowait()
            except queue.Empty:
                return
            cmd = self.keymap.lookup(code)
            if cmd is not None:
                self.session.on_command(cmd)

    def _poll_inputs(self) -> None:
        for device in self.inputs:
            device.poll(self.session.status, self.session.on_command)
            for note in device.take_notes():
                self._note(note)

    def _note(self, text: str) -> None:
        print(f"[{self.tool_name}] {text}", flush=True)
        self._messages.append((time.perf_counter(), text))
        self._messages = self._messages[-4:]

    # drawing
    def _configure_camera(self, viewer: Any) -> None:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False  # hide the sonar rays
        cam = viewer.cam
        if self.camera_mode == "topdown":
            hx, hy = self.env.scenario.arena_half
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = (0.0, 0.0, 0.0)
            cam.distance = 2.6 * max(hx, hy)
            cam.elevation = -89.0
            cam.azimuth = 90.0
        else:
            cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam.trackbodyid = self.env.handles.base_body
            cam.distance = 4.5
            cam.elevation = -50.0
            cam.azimuth = 135.0

    def _draw(self, scn: mujoco.MjvScene, status: SessionStatus) -> None:
        env = self.env
        self.overlay.begin(scn)
        if status.scenario_id != self._last_scenario or status.time == 0.0:
            self.overlay.reset_trail()
            self._last_scenario = status.scenario_id
        if self.show_beams:
            raw = env.last_observation
            origin, heading = env.lidar.origin_and_heading(env.data)
            stride = max(1, len(raw.lidar) // MAX_DRAWN_BEAMS)
            self.overlay.draw_lidar(scn, origin, heading, env.lidar_angles[::stride], raw.lidar[::stride],
                                    env.cfg.lidar.max_range)
        pose = env.pose()
        self.overlay.draw_trail(scn, pose, False)
        self.overlay.draw_robot_status(scn, pose, False, status.state == EpisodeState.RECORDING,
                                       status.executed)

    def _collect_messages(self, status: SessionStatus) -> None:
        now = time.perf_counter()
        new = status.messages[self._seen_messages:] if len(status.messages) >= self._seen_messages \
            else status.messages
        for m in new:
            print(f"[{self.tool_name}] {m}", flush=True)
            self._messages.append((now, m))
        self._seen_messages = len(status.messages)
        self._messages = self._messages[-4:]

    def _hud(self, status: SessionStatus) -> list[tuple[Any, Any, str, str]]:
        state = status.state.value.upper()
        rec = f"REC  {status.frames} frames" if status.state == EpisodeState.RECORDING else "rec off"
        top_left = f"{state}\n{rec}"
        sp, ex = status.setpoint, status.executed
        info_l = "scenario\ninstruction\ntime\nset-point\nexecuted\nsaved episodes"
        info_r = (f"{status.scenario_id}\n{status.instruction}\n{status.time:5.1f} / {status.time_limit:.0f} s\n"
                  f"v {sp[0]:+.2f}  w {sp[1]:+.2f}\nv {ex[0]:+.2f}  w {ex[1]:+.2f}\n{status.episodes_saved}")
        keys = self.keymap.help_lines()
        for device in self.inputs:
            keys = keys + device.help_lines()
        texts = [
            (FONT, mujoco.mjtGridPos.mjGRID_TOPLEFT, top_left, ""),
            (FONT_SMALL, mujoco.mjtGridPos.mjGRID_TOPRIGHT, info_l, info_r),
            (FONT_SMALL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "\n".join(k for k, _ in keys),
             "\n".join(v for _, v in keys)),
        ]
        now = time.perf_counter()
        recent = [m for t, m in self._messages if now - t < MESSAGE_SECONDS]
        if status.state == EpisodeState.ENDED and status.outcome:
            recent.insert(0, f"EPISODE ENDED: {status.outcome.upper()}  (Backspace = retry, 9 = new start, "
                             f"Enter = next layout)")
        if recent:
            texts.append((FONT_SMALL, mujoco.mjtGridPos.mjGRID_TOP, "\n".join(recent), ""))
        return texts

    def _preview(self, viewer: Any, status: SessionStatus) -> None:
        if not self.camera_preview or status.image is None or not hasattr(viewer, "set_images"):
            return
        img = status.image
        h, w = int(img.shape[0] * self.preview_scale), int(img.shape[1] * self.preview_scale)
        if self.preview_scale != 1.0:
            rows = (np.arange(h) / self.preview_scale).astype(int)
            cols = (np.arange(w) / self.preview_scale).astype(int)
            img = img[rows][:, cols]
        vp = viewer.viewport
        left = max(0, (vp.width if vp is not None else w) - w - 10)
        # MjrRect origin is the bottom-left corner of the window.  Pass the image top row first,
        # exactly as the camera produced it: Handle.set_images flips it for OpenGL itself.
        viewer.set_images((mujoco.MjrRect(left, 10, w, h), np.ascontiguousarray(img)))

    # loop
    def run(self) -> None:
        import mujoco.viewer

        ensure_viewer_supported()
        self.session.start()
        dt = self.env.control_dt / self.realtime_factor
        print(self.banner(), flush=True)
        try:
            with mujoco.viewer.launch_passive(self.env.model, self.env.data, key_callback=self._key_callback,
                                              show_left_ui=False, show_right_ui=False) as viewer:
                self._configure_camera(viewer)
                next_tick = time.perf_counter()
                while viewer.is_running():
                    self._drain_keys()
                    self._poll_inputs()
                    if self.env.external_reset_detected():
                        self.session.on_command(Command.RESET_EPISODE)
                    self.session.tick()
                    status = self.session.status()
                    self._collect_messages(status)
                    with viewer.lock():
                        self._draw(viewer.user_scn, status)
                    viewer.set_texts(self._hud(status))
                    self._preview(viewer, status)
                    viewer.sync()
                    if self.env.external_reset_detected():
                        self.session.on_command(Command.RESET_EPISODE)
                    next_tick += dt
                    delay = next_tick - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    elif delay < -0.25:  # fell behind (e.g. window dragged) -> resynchronise
                        next_tick = time.perf_counter()
        finally:
            for device in self.inputs:
                device.close()
            self.session.close()
            self._collect_messages(self.session.status())

    def banner(self) -> str:
        lines = [f"=== {self.tool_name}: keyboard controls (click the viewer window first) ==="]
        lines += [f"  {k:<10s} {v}" for k, v in self.keymap.help_lines()]
        for device in self.inputs:
            lines += [f"  {k:<20s} {v}" for k, v in device.help_lines()]
        lines.append("  Recording never starts automatically. Close the window to quit.")
        return "\n".join(lines)
