"""Task 1 - dataset schema and synchronised frame capture."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import EnvConfig
from ..sim.env import RawObservation
from .schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY, STATE_KEY, TASK_KEY


def dataset_features(env_cfg: EnvConfig, use_videos: bool = True) -> dict[str, dict[str, Any]]:
    """LeRobot feature specification of the Magni demonstrations.

    Returns a dict with exactly the four keys ``IMAGE_KEY``, ``LIDAR_KEY``,
    ``STATE_KEY`` and ``ACTION_KEY`` (the task string is not a feature: LeRobot
    stores it separately).  Every value is a dict with ``"dtype"``, ``"shape"``
    (a tuple) and ``"names"``:

    * image: dtype ``"video"`` if ``use_videos`` else ``"image"``, shape
      ``(height, width, 3)`` from ``env_cfg.camera``, names
      ``["height", "width", "channels"]``;
    * LiDAR: ``"float32"``, shape ``(env_cfg.lidar.num_beams,)``, names
      ``["beam_000", "beam_001", ...]`` (three digits, or more if needed);
    * state: ``"float32"``, shape ``(2,)``, names ``["v", "w"]`` (measured velocity);
    * action: ``"float32"``, shape ``(2,)``, names ``["v", "w"]`` (commanded velocity).
    """
    # TODO(student): build the feature dictionary
    cam = env_cfg.camera
    n_beams = env_cfg.lidar.num_beams

    return {
        IMAGE_KEY: {
            "dtype": "video" if use_videos else "image",
            "shape": (cam.height, cam.width, 3),
            "names": ["height", "width", "channels"],
        },
        LIDAR_KEY: {
            "dtype": "float32",
            "shape": (n_beams,),
            "names": [f"beam_{i:03d}" for i in range(n_beams)],
        },
        STATE_KEY: {
            "dtype": "float32",
            "shape": (2,),
            "names": ["v", "w"],
        },
        ACTION_KEY: {
            "dtype": "float32",
            "shape": (2,),
            "names": ["v", "w"],
        },
      }


def make_frame(raw: RawObservation, action: np.ndarray, instruction: str) -> dict[str, Any]:
    """One dataset frame from one synchronised observation and the action applied after it.

    Returns ``{IMAGE_KEY: uint8 (H, W, 3), LIDAR_KEY: float32 (N,), STATE_KEY:
    float32 (2,), ACTION_KEY: float32 (2,), TASK_KEY: str}`` where the image is
    ``raw.image``, the LiDAR scan ``raw.lidar``, the state ``raw.velocity`` and the
    task ``instruction``.  All arrays are new, C-contiguous copies, so changing
    ``raw`` or ``action`` afterwards never changes the frame.

    Raises ``ValueError`` if ``raw`` has no camera image, if the image is not
    ``(H, W, 3)``, if ``action`` does not hold exactly two finite numbers, if the
    LiDAR scan or the velocity contain non-finite values, or if ``instruction``
    is not a non-empty string.
    """
    # TODO(student): validate and copy the synchronised data
    img = raw.image
    if img is None:
        raise ValueError("Observation has no camera image")
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), but got {img.shape}")

    act = np.asarray(action, dtype=np.float64).reshape(-1)
    if act.size != 2 or not np.all(np.isfinite(act)):
        raise ValueError(f"action must be two finite numbers, but got {action}")

    lidar = np.asarray(raw.lidar)
    if not np.all(np.isfinite(lidar)):
        raise ValueError("LiDAR contains non finite values")
    vel = np.asarray(raw.velocity)
    if not np.all(np.isfinite(vel)):
        raise ValueError("Velocity contains non finite values")

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instructions must be a non-empty string")

    return {
        IMAGE_KEY: np.array(img, dtype=np.uint8, order="C", copy=True),
        LIDAR_KEY: np.array(lidar, dtype=np.float32, order="C", copy=True),
        STATE_KEY: np.array(vel, dtype=np.float32, order="C", copy=True),
        ACTION_KEY: np.array(act, dtype=np.float32, order="C", copy=True),
        TASK_KEY: instruction,
    }
