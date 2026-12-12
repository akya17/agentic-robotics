"""T2 - 3D localisation in the base frame: T2.1 a detected cube, T2.2 the bin."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from pickplace.interfaces import BinInfo
from .perception import Detection
from .transforms import backproject_depth, transform_points


@dataclass
class CubeEstimate:
    color: str
    position: np.ndarray   # (3,) cube CENTRE in the base frame [m]
    yaw: float             # rotation about base z, reduced to (-pi/4, pi/4] (cube is 90deg-symmetric)
    n_points: int          # number of depth points used


@dataclass
class BinEstimate:
    position: np.ndarray   # (2,) bin CENTRE (x, y) in the base frame [m]
    yaw: float             # rotation of the bin about base z, reduced to (-pi/4, pi/4] (a square bin is 90deg-symmetric)
    n_points: int          # number of depth points used


def wrap_cube_yaw(yaw: float) -> float:
    """Reduce an angle to the cube's 90-degree symmetry range (-pi/4, pi/4]."""
    y = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(np.pi / 4 if np.isclose(y, -np.pi / 4) else y)


def estimate_cube_pose(det: Detection, depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray,
                       cube_size: float) -> CubeEstimate | None:
    mask = np.asarray(det.mask, dtype=bool)
    depth = np.asarray(depth)
    if mask.ndim != 2 or depth.shape != mask.shape or cube_size <= 0:
        return None
    try:
        points_cam, _ = backproject_depth(depth, K, mask)
    except (ValueError, IndexError, TypeError):
        return None
    if points_cam.shape[0] < 8:
        return None
    valid = np.isfinite(points_cam).all(axis=1) & (points_cam[:, 2] > 0)
    points_cam = points_cam[valid]
    if points_cam.shape[0] < 8:
        return None
    points_base = transform_points(T_base_cam, points_cam)
    points_base = points_base[np.isfinite(points_base).all(axis=1)]
    if points_base.shape[0] < 8:
        return None

    # Filter points belonging to the top face
    z_cut = float(np.quantile(points_base[:, 2], 0.65))
    top = points_base[points_base[:, 2] >= z_cut]
    if top.shape[0] < 6:
        return None
    top_height = float(np.median(top[:, 2]))
    if not np.isfinite(top_height):
        return None

    # Reject table floor or high outliers
    if top_height < 0.005 or top_height > 0.20:
        return None

    xy = top[:, :2]
    yaw = 0.0
    if xy.shape[0] >= 4:
        try:
            hull = ConvexHull(xy)
            vertices = xy[hull.vertices]
            edges = np.roll(vertices, -1, axis=0) - vertices
            lengths = np.linalg.norm(edges, axis=1)
            candidates = (lengths >= 0.40 * cube_size) & (lengths <= 1.80 * cube_size)
            if np.any(candidates):
                angles = np.arctan2(edges[candidates, 1], edges[candidates, 0])
                yaw = wrap_cube_yaw(0.25 * math.atan2(
                    float(np.sin(4.0 * angles).mean()), float(np.cos(4.0 * angles).mean())))
        except QhullError:
            yaw = 0.0

    # Centroid: cube sits on table z=0 -> center is cube_size / 2.0
    center = np.array([float(np.median(xy[:, 0])), float(np.median(xy[:, 1])), cube_size / 2.0])
    return CubeEstimate(det.color, center, yaw, int(top.shape[0]))


def estimate_bin_pose(rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray,
                      bin_info: BinInfo) -> BinEstimate | None:
    """
    Localise the hidden bin from a single observation using depth-based geometric
    analysis and known bin dimensions. Return None if the bin is not in the FOV.
    """
    depth = np.asarray(depth)
    
    if depth.ndim != 2:
        return None
    
    points_cam, _ = backproject_depth(depth, K)
    
    if points_cam.shape[0] < 100:
        return None
    
    p = transform_points(T_base_cam, points_cam)

    outer = float(bin_info.outer[0])
    wh = float(bin_info.wall_height)
    
    
    # 1) upper part of the walls: above cubes (4 cm) and table, below the wall top (+ a few mm noise)
    sx, sy = bin_info.search_x, bin_info.search_y_abs
    
    keep = ((p[:, 2] > 0.5 * wh + 0.01) & (p[:, 2] < wh + 0.01)
            & (p[:, 0] > sx[0] - outer) & (p[:, 0] < sx[1] + outer)
            & (np.abs(p[:, 1]) > sy[0] - outer) & (np.abs(p[:, 1]) < sy[1] + outer))
    w = p[keep, :2]
    
    if w.shape[0] < 150:
        return None
    
    # side of the robot with more wall points
    side = w[:, 1] > 0
    w = w[side] if side.sum() >= (~side).sum() else w[~side]
    
    # drop far outliers: keep points within one bin diagonal of the median
    w = w[np.linalg.norm(w - np.median(w, axis=0), axis=1) < 0.8 * outer]
    if w.shape[0] < 150:
        return None

    def extents(theta):
        c, s_ = math.cos(theta), math.sin(theta)
        u = w[:, 0] * c + w[:, 1] * s_               # coordinates in a frame rotated by theta
        v = -w[:, 0] * s_ + w[:, 1] * c
        return u, v

    def area(theta):
        u, v = extents(theta)
        return np.ptp(u) * np.ptp(v)

    # 2) yaw: coarse search over the 90 deg symmetry range, then refine
    thetas = np.radians(np.arange(-45.0, 45.0, 1.0))
    best = thetas[int(np.argmin([area(t) for t in thetas]))]
    fine = best + np.radians(np.arange(-1.0, 1.0001, 0.05))
    yaw = float(fine[int(np.argmin([area(t) for t in fine]))])

    # 3) centre of the rectangle, rotated back into the base frame
    u, v = extents(yaw)
    du, dv = np.ptp(u), np.ptp(v)
    
    if not (0.75 * outer < du < 1.25 * outer and 0.75 * outer < dv < 1.25 * outer):
        return None                                  # not a bin-sized square
    
    uc, vc = 0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())
    c, s_ = math.cos(yaw), math.sin(yaw)
    centre = np.array([uc * c - vc * s_, uc * s_ + vc * c])
    
    
    return BinEstimate(position=centre, yaw=wrap_cube_yaw(yaw), n_points=int(w.shape[0]))