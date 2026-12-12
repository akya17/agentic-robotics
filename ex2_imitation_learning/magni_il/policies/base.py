"""The policy interface used by evaluation (provided infrastructure).

A policy sees exactly what the robot senses - camera image, LiDAR scan and
measured velocity - plus the episode's instruction.  :class:`PolicyObservation`
is built from :class:`~magni_il.sim.env.RawObservation` and has **no field for
the goal or the robot pose**, so nothing privileged can reach a policy through
it.

Evaluation loop (``magni_il/eval/runner.py``)::

    policy.reset()                                  # new episode
    while not done:
        action = policy.act(PolicyObservation.from_raw(raw, instruction))
        raw = env.step(action).raw
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from ..sim.env import RawObservation


@dataclass
class PolicyObservation:
    """One control step of sensor data (what a policy may use).

    ``image`` is rendered on first access (``image_fn``), so policies that do not
    look at the camera on a step - e.g. while executing a stored action chunk -
    cost no rendering.
    """

    lidar: np.ndarray  # (N,) float32 ranges (m)
    velocity: np.ndarray  # (2,) float32 measured [v, w]
    instruction: str  # e.g. "go to the red flag"
    image_fn: Callable[[], np.ndarray] | None = field(default=None, repr=False, compare=False)
    t: float = 0.0  # simulated time since the episode start (s)
    step: int = 0  # control-step index inside the episode

    @property
    def image(self) -> np.ndarray | None:
        """``(H, W, 3)`` uint8 RGB front-camera image (cached after the first access)."""
        if self.image_fn is None:
            return None
        if "_image" not in self.__dict__:
            self.__dict__["_image"] = self.image_fn()
        return self.__dict__["_image"]

    @classmethod
    def from_raw(cls, raw: RawObservation, instruction: str) -> "PolicyObservation":
        return cls(lidar=np.asarray(raw.lidar, np.float32), velocity=np.asarray(raw.velocity, np.float32),
                   instruction=str(instruction), image_fn=(lambda: raw.image) if raw.has_image else None,
                   t=float(raw.t), step=int(raw.step))


@runtime_checkable
class Policy(Protocol):
    """What the evaluator needs from a policy."""

    def reset(self) -> None:
        """Start a new episode (clear queued actions, ensembling buffers, ...)."""

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """The desired ``[v, w]`` for this control step, ``float`` array of shape ``(2,)``."""
