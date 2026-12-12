"""Task 1 - from key presses to body-velocity commands.

The MuJoCo viewer reports key *presses* only (no key releases, no auto-repeat),
so the robot is driven with **latched set-points**, like ``teleop_twist_keyboard``
in ROS: every drive key press changes a desired body velocity ``[v, w]`` that
stays in effect until it is changed again. The environment turns ``[v, w]``
into wheel speeds (provided differential-drive kinematics, acceleration ramp
and wheel servos), exactly like ``cmd_vel`` on the real robot.
"""
from __future__ import annotations

import numpy as np

from ..actions import ActionSpec
from ..config import TeleopConfig
from .keys import Command, DRIVE_COMMANDS


class TeleopController:
    """Latched keyboard set-point ``[v, w]`` (v in m/s forward, w in rad/s, counter-clockwise = left).

    Parameters
    ----------
    spec:
        Hardware limits of the robot (``spec.v_min <= v <= spec.v_max``,
        ``|w| <= spec.w_max``).
    cfg:
        Step sizes ``v_step`` / ``w_step`` (> 0, else ``ValueError``) and the
        optional tighter limits ``v_limit`` / ``w_limit`` (> 0 if given, else
        ``ValueError``; ``None`` = robot limit).

    The controller keeps a target speed and a target turn rate for the robot.

    Limits: the target speed and turn rate can never go beyond the robot's own limits, or
    beyond any tighter limits set for the session.

    Behaviour:
    * At the start, and after a reset, the robot is told to stand still.
    * Each drive key changes the target a little:
    - faster: increases the speed,
    - slower: decreases the speed,
    - turn left: turns more to the left,
    - turn right: turns more to the right,
    - stop: sets both the speed and the turn rate back to zero.
    Pressing a key at a limit has no further effect, but it still counts as a press.
    * Any other key is ignored.
    * The controller hands out a copy of the current target, so changing that copy
    does not change the controller itself.
    """

    def __init__(self, spec: ActionSpec, cfg: TeleopConfig | None = None) -> None:
        cfg = cfg or TeleopConfig()
        self.spec = spec
        self.cfg = cfg
        self.presses = 0
        v_lo = self.spec.v_min
        v_hi = self.spec.v_max
        w_hi = self.spec.w_max

        if cfg.v_step <= 0:
            raise ValueError(f"v_step must be > 0, but got {cfg.v_step}")
        if cfg.w_step <= 0:
            raise ValueError(f"w_step must be > 0, but got {cfg.w_step}")
        if cfg.v_limit is not None and cfg.v_limit <= 0:
            raise ValueError(f"v_limit must be > 0 or None, but got {cfg.v_limit}")
        if cfg.w_limit is not None and cfg.w_limit <= 0:
            raise ValueError(f"w_limit must be > 0 or None, but got {cfg.w_limit}")

        if cfg.v_limit is not None:
            v_hi = min(v_hi, cfg.v_limit)
            v_lo = max(v_lo, -cfg.v_limit)
        if cfg.w_limit is not None:
            w_hi = min(w_hi, cfg.w_limit)

        self._low = np.array([v_lo, -w_hi], dtype=np.float64)
        self._high = np.array([v_hi, w_hi], dtype=np.float64)
        self._setpoint = np.zeros(2, dtype=np.float64)

    @property
    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """``(low, high)``: float64 arrays ``[v_lo, -w_hi]`` and ``[v_hi, w_hi]``."""
        # TODO(student): return the limits
        return self._low.copy(), self._high.copy()

    @property
    def setpoint(self) -> np.ndarray:
        """Current set-point ``[v, w]`` (float64 copy)."""
        # TODO(student): return a copy of the set-point
        return self._setpoint.copy()

    def reset(self) -> None:
        """Set-point back to ``[0, 0]`` (the press counter is kept)."""
        # TODO(student): zero the set-point
        self._setpoint = np.zeros(2, dtype=np.float64)

    def handle(self, command: Command) -> bool:
        """Apply one key command; ``True`` if it was a drive command."""
        # TODO(student): update the latched set-point

        if command not in DRIVE_COMMANDS:
            return False

        self.presses += 1
        if command == command.FASTER:
            self._setpoint[0] += self.cfg.v_step
        elif command == command.SLOWER:
            self._setpoint[0] -= self.cfg.v_step
        elif command == command.TURN_LEFT:
            self._setpoint[1] += self.cfg.w_step
        elif command == command.TURN_RIGHT:
            self._setpoint[1] -= self.cfg.w_step
        elif command == command.STOP:
            self._setpoint[:] = 0

        self._setpoint = np.clip(self._setpoint, self._low, self._high)

        return True

    def command(self) -> np.ndarray:
        """The desired body velocity ``[v, w]`` to send to the robot (float32, shape (2,))."""
        # TODO(student): return the set-point as a float32 copy
        return self._setpoint.astype(np.float32)
