"""Decorations drawn into the viewer's ``user_scn``: LiDAR beams, controller
indicator, recording light, trajectory trail and the commanded motion."""
from __future__ import annotations

import math
from collections import deque

import mujoco
import numpy as np

IDENTITY = np.eye(3).reshape(-1)
COLOR_POLICY = np.array([0.15, 0.55, 1.0, 0.9], dtype=np.float32)
COLOR_HUMAN = np.array([1.0, 0.55, 0.05, 0.9], dtype=np.float32)
COLOR_RECORDING = np.array([1.0, 0.05, 0.05, 1.0], dtype=np.float32)
# controller indicator: cylinder above the robot (orange = HUMAN, blue = POLICY)
INDICATOR_RADIUS = 0.10  # m
INDICATOR_HALF_HEIGHT = 0.10  # m
INDICATOR_ALPHA = 0.45  # 0 = invisible, 1 = opaque


def _range_color(r: float, max_range: float) -> np.ndarray:
    """Red (close) -> yellow -> green (far)."""
    t = float(np.clip(r / max_range, 0.0, 1.0))
    return np.array([1.0 - t, min(1.0, 2 * t), 0.15, 0.55], dtype=np.float32)


class SceneOverlay:
    """Draws per-frame decorations; call :meth:`begin` once per frame first."""

    def __init__(self, trail_length: int = 600, trail_stride: int = 2) -> None:
        self.trail: deque[np.ndarray] = deque(maxlen=trail_length)
        self.trail_stride = trail_stride
        self._frame = 0

    # ---------------------------------------------------------- primitives
    @staticmethod
    def _next(scn: mujoco.MjvScene) -> mujoco.MjvGeom | None:
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        return g

    def line(self, scn: mujoco.MjvScene, p0: np.ndarray, p1: np.ndarray, rgba: np.ndarray,
             width: float = 2.0) -> None:
        g = self._next(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), IDENTITY, rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(p0, np.float64),
                             np.asarray(p1, np.float64))

    def sphere(self, scn: mujoco.MjvScene, pos: np.ndarray, radius: float, rgba: np.ndarray) -> None:
        g = self._next(scn)
        if g is not None:
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                                np.asarray(pos, np.float64), IDENTITY, rgba)

    def cylinder(self, scn: mujoco.MjvScene, pos: np.ndarray, radius: float, half_height: float,
                 rgba: np.ndarray) -> None:
        g = self._next(scn)
        if g is not None:  # mjv_initGeom takes model-style sizes: cylinder = (radius, half-height)
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius, half_height, 0.0]),
                                np.asarray(pos, np.float64), IDENTITY, rgba)

    def arrow(self, scn: mujoco.MjvScene, p0: np.ndarray, p1: np.ndarray, rgba: np.ndarray,
              width: float = 0.025) -> None:
        if np.linalg.norm(np.asarray(p1) - np.asarray(p0)) < 1e-3:
            return
        g = self._next(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), IDENTITY, rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(p0, np.float64),
                             np.asarray(p1, np.float64))

    # frame
    def begin(self, scn: mujoco.MjvScene) -> None:
        scn.ngeom = 0
        self._frame += 1

    def reset_trail(self) -> None:
        self.trail.clear()

    def draw_lidar(self, scn: mujoco.MjvScene, origin: np.ndarray, heading: float,
                   angles: np.ndarray, ranges: np.ndarray, max_range: float) -> None:
        for a, r in zip(angles, ranges):
            d = np.array([math.cos(a + heading), math.sin(a + heading), 0.0])
            end = origin + d * r
            col = _range_color(r, max_range)
            self.line(scn, origin, end, col, width=1.5)
            if r < max_range - 1e-6:
                self.sphere(scn, end, 0.018, col * np.array([1, 1, 1, 0]) + np.array([0, 0, 0, 1]))

    def draw_robot_status(self, scn: mujoco.MjvScene, pose: np.ndarray, policy_active: bool,
                          recording: bool, command: np.ndarray) -> None:
        x, y, yaw = pose
        col = COLOR_POLICY if policy_active else COLOR_HUMAN
        indicator = col.copy()
        indicator[3] = INDICATOR_ALPHA
        self.cylinder(scn, np.array([x - 0.12, y, 0.62]), INDICATOR_RADIUS, INDICATOR_HALF_HEIGHT, indicator)
        if recording:
            blink = 0.55 + 0.45 * math.sin(self._frame * 0.35)
            self.sphere(scn, np.array([x - 0.12, y, 0.80]), 0.06,
                        COLOR_RECORDING * np.array([1, 1, 1, blink], dtype=np.float32))
        v, w = float(command[0]), float(command[1])
        start = np.array([x, y, 0.45])
        tip = start + np.array([math.cos(yaw), math.sin(yaw), 0.0]) * (0.25 + 1.2 * v)
        self.arrow(scn, start, tip, col)
        if abs(w) > 1e-3:  # curved hint for the turn direction
            side = 1.0 if w > 0 else -1.0
            lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0]) * side
            self.arrow(scn, tip, tip + lat * (0.15 + 0.2 * abs(w)), col, width=0.018)

    def draw_trail(self, scn: mujoco.MjvScene, position: np.ndarray, policy_active: bool) -> None:
        if self._frame % self.trail_stride == 0:
            p = np.array([position[0], position[1], 0.02, 1.0 if policy_active else 0.0])
            self.trail.append(p)
        pts = list(self.trail)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            col = COLOR_POLICY if p1[3] > 0.5 else COLOR_HUMAN
            self.line(scn, p0[:3], p1[:3], col, width=3.0)
