"""Planar 2-D LiDAR implemented with MuJoCo ray casting (``mj_multiRay``).

Beam angles (radians, robot frame, counter-clockwise, 0 = straight ahead) follow
:func:`beam_angles`: a 360 deg sensor spaces ``num_beams`` beams ``360/num_beams``
apart starting at -180 deg (beam ``num_beams/2`` points straight ahead); a sensor
with a smaller field of view spreads them from ``-fov/2`` to ``+fov/2`` inclusive.
Only geoms in group 0 (obstacles and arena walls) are visible, so the robot never
sees itself, the floor or the goal markers.  Readings beyond ``max_range`` (no
return) are reported as ``max_range``.
"""
from __future__ import annotations

import inspect

import mujoco
import numpy as np

from ..config import LidarSensorConfig
from .scene_builder import GROUP_OBSTACLE


def _multiray_accepts_normal() -> bool:
    """``mj_multiRay`` gained a ``normal`` output in MuJoCo 3.x; support both forms."""
    try:
        doc = mujoco.mj_multiRay.__doc__ or ""
        return "normal" in doc.split(")")[0] or "normal" in str(inspect.signature(mujoco.mj_multiRay))
    except (TypeError, ValueError):  # pybind functions may lack a signature
        return "normal" in (mujoco.mj_multiRay.__doc__ or "")


def beam_angles(cfg: LidarSensorConfig) -> np.ndarray:
    """Beam angles (rad) of a scan with ``cfg.num_beams`` beams over ``cfg.fov_deg``."""
    fov = np.deg2rad(cfg.fov_deg)
    n = cfg.num_beams
    if cfg.fov_deg >= 360.0:
        return -np.pi + np.arange(n) * (2.0 * np.pi / n)
    return -fov / 2.0 + np.arange(n) * (fov / (n - 1))


class Lidar2D:
    """Simulated planar LiDAR attached to a site of the robot."""

    def __init__(self, model: mujoco.MjModel, site_id: int, cfg: LidarSensorConfig) -> None:
        self.model = model
        self.site_id = site_id
        self.cfg = cfg
        self.angles = beam_angles(cfg)
        self._local_dirs = np.stack([np.cos(self.angles), np.sin(self.angles), np.zeros_like(self.angles)], 1)
        n = cfg.num_beams
        self._geomid = np.zeros(n, dtype=np.int32)
        self._dist = np.zeros(n, dtype=np.float64)
        self._normal = np.zeros(3 * n, dtype=np.float64)
        self._geomgroup = np.zeros(6, dtype=np.uint8)
        self._geomgroup[GROUP_OBSTACLE] = 1
        self._with_normal = _multiray_accepts_normal()

    @property
    def num_beams(self) -> int:
        return self.cfg.num_beams

    def origin_and_heading(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        mat = data.site_xmat[self.site_id].reshape(3, 3)
        return data.site_xpos[self.site_id].copy(), float(np.arctan2(mat[1, 0], mat[0, 0]))

    def world_directions(self, data: mujoco.MjData) -> np.ndarray:
        """Unit beam directions in world coordinates, kept horizontal."""
        _, heading = self.origin_and_heading(data)
        c, s = np.cos(self.angles + heading), np.sin(self.angles + heading)
        return np.stack([c, s, np.zeros_like(c)], axis=1)

    def scan(self, data: mujoco.MjData, rng: np.random.Generator | None = None) -> np.ndarray:
        """Return ``num_beams`` ranges in metres (float64)."""
        origin, _ = self.origin_and_heading(data)
        vec = np.ascontiguousarray(self.world_directions(data).reshape(-1))
        args = [self.model, data, origin, vec, self._geomgroup, 1, -1, self._geomid, self._dist]
        if self._with_normal:
            args.append(None)
        args += [self.cfg.num_beams, self.cfg.max_range]
        mujoco.mj_multiRay(*args)
        ranges = np.where(self._dist < 0, self.cfg.max_range, self._dist)
        if rng is not None and self.cfg.noise_std > 0:
            hit = self._dist >= 0
            ranges = ranges + hit * rng.normal(0.0, self.cfg.noise_std, size=ranges.shape)
        return np.clip(ranges, self.cfg.min_range, self.cfg.max_range)
