"""Task 4 - turning the robot's sensors into SmolVLA inputs.

SmolVLA reads camera images, a short list of numbers (the "state", at most 32)
and an instruction. It has no LiDAR input, so you design how the scan gets in:

* variant ``B``: as an **image**, given to SmolVLA as a second camera (:func:`lidar_image`);
* variant ``C``: as **numbers in the state**, after ``[v, w]`` (:func:`lidar_state`).

Variant ``A`` uses the camera only. The same functions build the training data
and run the trained policy, so both always see identical inputs.
"""
from __future__ import annotations

import numpy as np

from ...config import LidarSensorConfig, VLAInputsConfig
from ...data.schema import IMAGE_KEY, STATE_KEY
from ...sim.lidar import beam_angles
from .settings import LIDAR_IMAGE_KEY


def _clean_scan(ranges: np.ndarray, cfg: LidarSensorConfig) -> np.ndarray:
    """Clip measured ranges in metres. Missing beams represent no return."""
    scan = np.asarray(ranges, dtype=np.float32)
    if scan.shape != (cfg.num_beams,):
        raise ValueError(f"expected {cfg.num_beams} LiDAR beams, got {scan.shape}")
    scan = np.where(np.isfinite(scan), scan, cfg.max_range)
    return np.clip(scan, cfg.min_range, cfg.max_range)


def lidar_state(ranges: np.ndarray, lidar_cfg: LidarSensorConfig, size: int) -> np.ndarray:
    """Your summary of one scan as ``size`` numbers (variant C).

    ``ranges`` is one scan as recorded (metres, one value per beam, in the order
    of ``beam_angles(lidar_cfg)``; readings may be missing: ``inf`` or ``nan``).
    Returns a finite ``float32`` array of shape ``(size,)``; the same scan always
    gives the same values.
    """
    if size < 1:
        raise ValueError("LiDAR state size must be positive")
    scan = _clean_scan(ranges, lidar_cfg)
    # Equal angular sectors follow the scanner's beam order. A narrow nearby
    # obstacle should survive even if the other beams see clear space.
    sector = np.arange(scan.size) * size // scan.size
    nearest = np.full(size, lidar_cfg.max_range, dtype=np.float32)
    np.minimum.at(nearest, sector, scan)
    return nearest / lidar_cfg.max_range


def lidar_image(ranges: np.ndarray, lidar_cfg: LidarSensorConfig, size: int) -> np.ndarray:
    """Your picture of one scan (variant B).

    ``ranges`` as for :func:`lidar_state`. Returns a ``uint8`` RGB image of shape
    ``(size, size, 3)``; the same scan always gives the same picture.
    """
    if size < 1:
        raise ValueError("LiDAR image size must be positive")
    scan = _clean_scan(ranges, lidar_cfg)
    hits = scan < lidar_cfg.max_range
    angles = beam_angles(lidar_cfg)[hits]
    center = (size - 1) / 2
    radius = scan[hits] * (center / lidar_cfg.max_range)
    # Robot at centre, forward up, left to the left. Draw only actual hits.
    rows = np.rint(center - radius * np.cos(angles)).astype(int)
    cols = np.rint(center - radius * np.sin(angles)).astype(int)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    # Thicken returns slightly so the second camera can see them after resizing.
    for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        image[np.clip(rows + dr, 0, size - 1), np.clip(cols + dc, 0, size - 1)] = 255
    return image


def vla_observation(image: np.ndarray, lidar: np.ndarray, velocity: np.ndarray, inputs: VLAInputsConfig,
                    lidar_cfg: LidarSensorConfig) -> dict[str, np.ndarray]:
    """Everything SmolVLA sees at one step, under the dataset's feature names.

    * ``IMAGE_KEY``: the camera image, unchanged (``uint8``, height x width x 3);
    * ``LIDAR_IMAGE_KEY`` (variant B only): :func:`lidar_image`, ``inputs.lidar_image_size`` pixels square;
    * ``STATE_KEY``: ``float32``, ``[v, w]`` followed (variant C only) by
      :func:`lidar_state` with ``inputs.lidar_state_size`` values - ``inputs.state_dim`` values in all.
    """
    inputs.validate()
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("front camera must supply an H x W x 3 uint8 image")
    state = np.asarray(velocity, dtype=np.float32)
    if state.shape != (2,):
        raise ValueError("velocity must contain [v, w]")
    observation = {IMAGE_KEY: image}
    if inputs.uses_lidar_image:
        observation[LIDAR_IMAGE_KEY] = lidar_image(lidar, lidar_cfg, inputs.lidar_image_size)
    if inputs.uses_lidar_state:
        sectors = lidar_state(lidar, lidar_cfg, inputs.lidar_state_size)
        state = np.concatenate((state, sectors))
    observation[STATE_KEY] = state
    return observation
