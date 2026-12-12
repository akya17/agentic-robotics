"""Action space definition: continuous desired body velocities ``[v, w]``.

``v`` is the desired forward speed in m/s (robot +x axis) and ``w`` the desired
yaw rate in rad/s (counter-clockwise positive, i.e. turning *left*).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ControlConfig

ACTION_NAMES: tuple[str, str] = ("v", "w")
ACTION_DIM: int = 2


@dataclass(frozen=True)
class ActionSpec:
    """Box bounds of the action space; shared by teleop, policies and the env."""

    v_min: float
    v_max: float
    w_max: float

    @classmethod
    def from_control(cls, control: ControlConfig) -> "ActionSpec":
        return cls(control.v_min, control.v_max, control.w_max)

    @property
    def dim(self) -> int:
        return ACTION_DIM

    @property
    def low(self) -> np.ndarray:
        return np.array([self.v_min, -self.w_max], dtype=np.float32)

    @property
    def high(self) -> np.ndarray:
        return np.array([self.v_max, self.w_max], dtype=np.float32)

    def clip(self, action: np.ndarray) -> np.ndarray:
        """Hardware-level clip used by the environment (last line of defence).

        Non-finite entries are replaced by zero (stop), which is the safe action.
        """
        a = np.asarray(action, dtype=np.float64).reshape(ACTION_DIM)
        a = np.where(np.isfinite(a), a, 0.0)
        return np.clip(a, self.low, self.high)

    def contains(self, action: np.ndarray, atol: float = 1e-6) -> bool:
        a = np.asarray(action, dtype=np.float64).reshape(-1, ACTION_DIM)
        return bool(
            np.all(np.isfinite(a))
            and np.all(a >= self.low - atol)
            and np.all(a <= self.high + atol)
        )

    def to_dict(self) -> dict[str, float]:
        return {"v_min": self.v_min, "v_max": self.v_max, "w_max": self.w_max}
