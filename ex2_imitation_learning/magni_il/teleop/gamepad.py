"""Driving with a gamepad (provided, optional: needs ``pip install pygame``).

A gamepad works like a second keyboard: it sends the same commands
(:class:`~magni_il.teleop.keys.Command`) to your teleoperation session as the
keys do, so your controller and session are used unchanged and the recordings
are the same as keyboard recordings. The keyboard keeps working alongside.

* **Left stick**: drive. How far you push sets the speed and the turn rate,
  in the steps of your controller (``v_step``, ``w_step`` in
  ``configs/teleop.yaml``); let go and the robot stops.
* **D-pad**: like the arrow keys (each press changes the set-point by one step).
* **Buttons**: recording and episode commands, see ``configs/gamepad.yaml``.
  Button names follow the Xbox layout; on a PlayStation pad A = Cross,
  B = Circle, X = Square, Y = Triangle.

Most gamepads (Xbox, PlayStation, Switch Pro, Logitech, 8BitDo, ...) are
recognised with this standard layout. A device that is not falls back to raw
axis and button numbers, set in ``configs/gamepad.yaml``;
``python scripts/check_gamepad.py`` shows what your device reports.

Tested on Linux with a virtual gamepad; meant for Windows and Linux. On macOS
(where the viewer needs ``mjpython``) gamepad input is untested.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import load_yaml
from ..paths import CONFIG_DIR
from .keys import Command
from .session_api import EpisodeState, SessionStatus

DEFAULT_GAMEPAD_CONFIG = CONFIG_DIR / "gamepad.yaml"
AXES = ("leftx", "lefty", "rightx", "righty", "lefttrigger", "righttrigger")
BUTTONS = ("a", "b", "x", "y", "back", "guide", "start", "leftstick", "rightstick", "leftshoulder",
           "rightshoulder", "dpup", "dpdown", "dpleft", "dpright", "lefttrigger", "righttrigger")
TRIGGER_PRESSED = 0.5  # a trigger used as a button counts as pressed beyond this
RECONNECT_S = 1.0
_LABEL = {"a": "A", "b": "B", "x": "X", "y": "Y", "back": "Back/View", "guide": "Guide", "start": "Start/Menu",
          "leftstick": "L-stick press", "rightstick": "R-stick press", "leftshoulder": "LB/L1",
          "rightshoulder": "RB/R1", "dpup": "D-pad up", "dpdown": "D-pad down", "dpleft": "D-pad left",
          "dpright": "D-pad right", "lefttrigger": "LT/L2", "righttrigger": "RT/R2"}


def command_by_name(name: str) -> Command:
    try:
        return Command[name.upper()]
    except KeyError:
        raise ValueError(f"unknown command {name!r}; choose from {[c.name.lower() for c in Command]}") from None


# settings
@dataclass(frozen=True)
class RawLayout:
    """Axis and button numbers of a device that is not recognised as a standard gamepad."""

    axes: dict[str, int] = field(default_factory=lambda: {"leftx": 0, "lefty": 1, "rightx": 2, "righty": 3})
    buttons: dict[str, int] = field(default_factory=lambda: {
        "a": 0, "b": 1, "x": 2, "y": 3, "leftshoulder": 4, "rightshoulder": 5, "back": 6, "start": 7})
    dpad_hat: int | None = 0  # the hat that acts as the D-pad (None: none)


@dataclass(frozen=True)
class GamepadConfig:
    """Settings of ``configs/gamepad.yaml``."""

    device: int = 0  # which gamepad, if several are connected
    drive_axis: str = "lefty"  # pushing it up drives forward
    turn_axis: str = "leftx"  # pushing it left turns left
    deadzone: float = 0.15  # stick values closer to the centre than this count as centred
    buttons: dict[str, str] = field(default_factory=lambda: {
        "a": "record_start", "b": "record_stop", "x": "record_discard", "y": "new_start",
        "start": "next_scenario", "back": "reset_episode", "rightshoulder": "stop",
        "dpup": "faster", "dpdown": "slower", "dpleft": "turn_left", "dpright": "turn_right"})
    raw: RawLayout = field(default_factory=RawLayout)

    def __post_init__(self) -> None:
        for name in (self.drive_axis, self.turn_axis):
            if name not in AXES:
                raise ValueError(f"unknown axis {name!r}; choose from {AXES}")
        if not 0.0 <= self.deadzone < 0.9:
            raise ValueError("deadzone must be in [0, 0.9)")
        for button, command in self.buttons.items():
            if button not in BUTTONS:
                raise ValueError(f"unknown button {button!r}; choose from {BUTTONS}")
            command_by_name(command)

    @property
    def bindings(self) -> dict[str, Command]:
        return {b: command_by_name(c) for b, c in self.buttons.items()}

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "GamepadConfig":
        d = dict(load_yaml(path or DEFAULT_GAMEPAD_CONFIG).get("gamepad", {}))
        raw = d.pop("raw", None)
        unknown = set(d) - {"device", "drive_axis", "turn_axis", "deadzone", "buttons"}
        if unknown:
            raise ValueError(f"unknown gamepad settings {sorted(unknown)}")
        if raw is not None:
            raw = dict(raw)
            d["raw"] = RawLayout(axes={str(k): int(v) for k, v in raw.get("axes", RawLayout().axes).items()},
                                 buttons={str(k): int(v) for k, v in raw.get("buttons", RawLayout().buttons).items()},
                                 dpad_hat=raw.get("dpad_hat", 0))
        if "buttons" in d:
            d["buttons"] = {str(k): str(v) for k, v in (d["buttons"] or {}).items()}
        return cls(**d)


def setpoint_limits(spec: Any, teleop: Any) -> tuple[np.ndarray, np.ndarray]:
    """The controller's set-point limits ``(low, high)`` as documented in ``TeleopController``."""
    v_hi, v_lo, w_hi = spec.v_max, spec.v_min, spec.w_max
    if teleop.v_limit is not None:
        v_hi, v_lo = min(v_hi, teleop.v_limit), max(v_lo, -teleop.v_limit)
    if teleop.w_limit is not None:
        w_hi = min(w_hi, teleop.w_limit)
    return np.array([v_lo, -w_hi]), np.array([v_hi, w_hi])


# state of a pad
@dataclass
class PadState:
    """One reading of a gamepad: axes in [-1, 1] (triggers in [0, 1]) and the pressed buttons."""

    axes: dict[str, float] = field(default_factory=dict)
    pressed: frozenset[str] = frozenset()


def shape_axis(value: float, deadzone: float) -> float:
    """``0`` inside the dead zone, then rising linearly to ``+-1`` at full deflection."""
    a = abs(float(value))
    if a <= deadzone:
        return 0.0
    return math.copysign(min(1.0, (a - deadzone) / (1.0 - deadzone)), value)


class StickLevels:
    """Turns a stick position into a number of controller steps, with hysteresis.

    Near the border between two steps a slightly shaking thumb would make the
    set-point flicker; a new step is only taken once the stick is clearly past
    the border (by ``hysteresis`` of a step).
    """

    def __init__(self, hysteresis: float = 0.2) -> None:
        self.hysteresis = float(hysteresis)
        self.level = 0

    def update(self, steps: float) -> int:
        nearest = int(round(steps))
        if nearest != self.level and abs(steps - self.level) < 0.5 + self.hysteresis:
            return self.level
        self.level = nearest
        return self.level

    def reset(self) -> None:
        self.level = 0


# gamepad input
class GamepadInput:
    """Turns gamepad readings into session commands, once per control period.

    ``steps`` are the controller's ``(v_step, w_step)`` and ``limits`` its
    ``(low, high)`` set-point limits (``TeleopController.limits``). ``backend``
    reads the device (default: pygame).
    """

    def __init__(self, cfg: GamepadConfig, *, steps: tuple[float, float],
                 limits: tuple[np.ndarray, np.ndarray], backend: Any | None = None) -> None:
        self.cfg = cfg
        self.v_step, self.w_step = (float(s) for s in steps)
        self.low, self.high = (np.asarray(x, dtype=np.float64) for x in limits)
        self.backend = backend if backend is not None else PygameBackend(cfg)
        self.bindings = cfg.bindings
        self.notes: list[str] = []
        self._held: frozenset[str] = frozenset()
        self._stick_active = False
        self._v, self._w = StickLevels(), StickLevels()
        self._next_connect = 0.0
        self._connected = False
        if sys.platform == "darwin":
            self.notes.append("note: gamepad input is untested on macOS")
        self._try_connect(announce_missing=True)

    # device
    def _try_connect(self, announce_missing: bool = False) -> None:
        self._next_connect = time.monotonic() + RECONNECT_S
        name = self.backend.connect()
        if name:
            self._connected = True
            self._held = frozenset()
            self.notes.append(f"gamepad connected: {name}")
        elif announce_missing:
            self.notes.append("no gamepad found - connect one (keyboard works meanwhile)")

    @property
    def connected(self) -> bool:
        return self._connected

    # polling
    def poll(self, status: Callable[[], SessionStatus], send: Callable[[Command], None]) -> None:
        """Read the pad and send this period's commands (``status`` gives the session's current status)."""
        if not self._connected:
            if time.monotonic() >= self._next_connect:
                self._try_connect()
            if not self._connected:
                return
        state = self.backend.read()
        if state is None:  # unplugged
            self._connected = False
            self.notes.append("gamepad disconnected - robot stopped")
            if self._stick_active or np.any(status().setpoint):
                if status().state != EpisodeState.ENDED:
                    send(Command.STOP)
            self._stick_active = False
            self._v.reset(), self._w.reset()
            return
        for button in sorted(state.pressed - self._held, key=BUTTONS.index):  # newly pressed
            command = self.bindings.get(button)
            if command is not None:
                send(command)
        self._held = state.pressed
        self._drive(state, status(), send)

    def _drive(self, state: PadState, st: SessionStatus, send: Callable[[Command], None]) -> None:
        forward = -shape_axis(state.axes.get(self.cfg.drive_axis, 0.0), self.cfg.deadzone)  # stick up = forward
        left = -shape_axis(state.axes.get(self.cfg.turn_axis, 0.0), self.cfg.deadzone)  # stick left = left turn
        active = forward != 0.0 or left != 0.0
        if st.state == EpisodeState.ENDED:  # the robot cannot move; drive commands would only be refused
            self._stick_active = False
            self._v.reset(), self._w.reset()
            return
        if not active:
            if self._stick_active:  # let go: stop
                self._stick_active = False
                self._v.reset(), self._w.reset()
                if np.any(st.setpoint):
                    send(Command.STOP)
            return
        self._stick_active = True
        v = forward * (self.high[0] if forward > 0 else -self.low[0])
        w = left * self.high[1]
        v_target = float(np.clip(self._v.update(v / self.v_step) * self.v_step, self.low[0], self.high[0]))
        w_target = float(np.clip(self._w.update(w / self.w_step) * self.w_step, self.low[1], self.high[1]))
        sp = np.asarray(st.setpoint, dtype=np.float64)
        n_v = int(round((v_target - sp[0]) / self.v_step))
        n_w = int(round((w_target - sp[1]) / self.w_step))
        for _ in range(abs(n_v)):
            send(Command.FASTER if n_v > 0 else Command.SLOWER)
        for _ in range(abs(n_w)):
            send(Command.TURN_LEFT if n_w > 0 else Command.TURN_RIGHT)

    def take_notes(self) -> list[str]:
        notes, self.notes = self.notes, []
        return notes

    def help_lines(self) -> list[tuple[str, str]]:
        lines = [("Pad: left stick", "drive (how far = how fast; let go = stop)")]
        lines += [(f"Pad: {_LABEL[b]}", c.value) for b, c in self.bindings.items()]
        return lines

    def close(self) -> None:
        self.backend.close()


# pygame
def import_pygame() -> Any:
    """Import pygame for reading gamepads only: no window, input also while the viewer has the focus."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # pygame opens no window of its own
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")  # the MuJoCo window has the focus
    try:
        import pygame
        from pygame._sdl2 import controller
    except ImportError as err:
        raise RuntimeError("gamepad support needs pygame: pip install pygame") from err
    if not pygame.display.get_init():
        pygame.display.init()
    pygame.joystick.init()
    controller.init()
    return pygame


class PygameBackend:
    """Reads one gamepad with pygame (SDL's game-controller layout, or raw numbers as a fallback)."""

    def __init__(self, cfg: GamepadConfig) -> None:
        self.cfg = cfg
        self.pg = import_pygame()
        from pygame._sdl2 import controller

        self._controller_mod = controller
        self.device: Any = None
        self.standard = False
        self.name = ""

    def devices(self) -> list[tuple[int, str, bool]]:
        """``(index, name, recognised as a standard gamepad)`` of every connected device."""
        self.pg.event.pump()
        out = []
        for i in range(self.pg.joystick.get_count()):
            out.append((i, self.pg.joystick.Joystick(i).get_name(), bool(self._controller_mod.is_controller(i))))
        return out

    def connect(self) -> str:
        self.pg.event.pump()
        i = self.cfg.device
        if i >= self.pg.joystick.get_count():
            return ""
        if self._controller_mod.is_controller(i):
            self.device, self.standard = self._controller_mod.Controller(i), True
            self.name = self.device.name
        else:
            self.device, self.standard = self.pg.joystick.Joystick(i), False
            self.device.init()
            self.name = f"{self.device.get_name()} (not a standard gamepad: raw numbers from configs/gamepad.yaml)"
        return self.name

    def _attached(self) -> bool:
        try:
            return bool(self.device.attached() if self.standard else self.device.get_init())
        except Exception:  # noqa: BLE001 - the device went away
            return False

    def read(self) -> PadState | None:
        self.pg.event.get()  # pump and drop the event queue; the state is read below
        if self.device is None or not self._attached() or self.pg.joystick.get_count() <= self.cfg.device:
            self.device = None
            return None
        if self.standard:
            return self._read_standard()
        return self._read_raw()

    def _read_standard(self) -> PadState:
        pg, dev = self.pg, self.device
        axes = {name: float(np.clip(dev.get_axis(getattr(pg, const)) / 32767.0, -1.0, 1.0))
                for name, const in _AXIS_CONST.items()}
        pressed = {b for b, const in _BUTTON_CONST.items() if dev.get_button(getattr(pg, const))}
        pressed |= {t for t in ("lefttrigger", "righttrigger") if axes[t] > TRIGGER_PRESSED}
        return PadState(axes, frozenset(pressed))

    def _read_raw(self) -> PadState:
        dev, raw = self.device, self.cfg.raw
        axes = {name: float(dev.get_axis(i)) for name, i in raw.axes.items() if i < dev.get_numaxes()}
        pressed = {name for name, i in raw.buttons.items() if i < dev.get_numbuttons() and dev.get_button(i)}
        if raw.dpad_hat is not None and raw.dpad_hat < dev.get_numhats():
            hx, hy = dev.get_hat(raw.dpad_hat)
            pressed |= {n for n, on in (("dpleft", hx < 0), ("dpright", hx > 0), ("dpup", hy > 0),
                                        ("dpdown", hy < 0)) if on}
        return PadState(axes, frozenset(pressed))

    def raw_values(self) -> tuple[list[float], list[int], list[tuple[int, int]]] | None:
        """Everything the device reports by number (for ``check_gamepad.py``)."""
        if self.device is None:
            return None
        self.pg.event.pump()
        joy = self.device.as_joystick() if self.standard else self.device
        return ([round(joy.get_axis(i), 2) for i in range(joy.get_numaxes())],
                [i for i in range(joy.get_numbuttons()) if joy.get_button(i)],
                [joy.get_hat(i) for i in range(joy.get_numhats())])

    def close(self) -> None:
        self.device = None


_AXIS_CONST = {"leftx": "CONTROLLER_AXIS_LEFTX", "lefty": "CONTROLLER_AXIS_LEFTY",
               "rightx": "CONTROLLER_AXIS_RIGHTX", "righty": "CONTROLLER_AXIS_RIGHTY",
               "lefttrigger": "CONTROLLER_AXIS_TRIGGERLEFT", "righttrigger": "CONTROLLER_AXIS_TRIGGERRIGHT"}
_BUTTON_CONST = {"a": "CONTROLLER_BUTTON_A", "b": "CONTROLLER_BUTTON_B", "x": "CONTROLLER_BUTTON_X",
                 "y": "CONTROLLER_BUTTON_Y", "back": "CONTROLLER_BUTTON_BACK", "guide": "CONTROLLER_BUTTON_GUIDE",
                 "start": "CONTROLLER_BUTTON_START", "leftstick": "CONTROLLER_BUTTON_LEFTSTICK",
                 "rightstick": "CONTROLLER_BUTTON_RIGHTSTICK", "leftshoulder": "CONTROLLER_BUTTON_LEFTSHOULDER",
                 "rightshoulder": "CONTROLLER_BUTTON_RIGHTSHOULDER", "dpup": "CONTROLLER_BUTTON_DPAD_UP",
                 "dpdown": "CONTROLLER_BUTTON_DPAD_DOWN", "dpleft": "CONTROLLER_BUTTON_DPAD_LEFT",
                 "dpright": "CONTROLLER_BUTTON_DPAD_RIGHT"}
