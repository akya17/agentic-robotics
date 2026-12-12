"""T3 - Coordinate transformations and forward kinematics.

Conventions: T_a_b is the 4x4 homogeneous pose of frame b expressed in frame a, so that p_a = T_a_b @ p_b.
"""
from __future__ import annotations

import numpy as np

D_FLANGE = 0.107          # flange offset along z7 [m]
HAND_YAW = -np.pi / 4     # hand frame is the flange rotated by -45 deg about z


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """TODO(T3.1): 4x4 homogeneous transform from a 3x3 rotation and a 3-vector."""

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T



def invert_T(T: np.ndarray) -> np.ndarray:
    """TODO(T3.2): inverse of a rigid transform WITHOUT calling np.linalg.inv (use R^T)."""

    # extract R and t
    R = T[:3, :3]
    t = T[:3, 3]

    T_inverted = np.eye(4)

    # transpose R
    R_T = R.T
    T_inverted[:3, :3] = R_T

    # -R^T * t
    T_inverted[:3, 3] = -R_T @ t

    return T_inverted


def rot_z(angle: float) -> np.ndarray:
    """TODO(T3.3): 3x3 rotation about z by `angle` [rad]."""

    cos = np.cos(angle)
    sin = np.sin(angle)

    M = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])

    return M



def dh_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """
    TODO(T3.4): a modified-DH link transformation by composing the specified rotations and
    translations to compute the homogeneous transform for a single robot link.
    """

    # rotate X by alpha
    cos = np.cos(alpha)
    sin = np.sin(alpha)

    Rx = make_T(np.array([[1, 0, 0],[0, cos, -sin],[0, sin, cos]]), np.zeros(3))

    # shift along x by a
    Tx = make_T(np.eye(3), np.array([a, 0, 0]))

    # rotate z axis by theta
    Rz = make_T(rot_z(theta), np.zeros(3))

    # shift along z by d

    Tz = make_T(np.eye(3), np.array([0, 0, d]))

    return Rx @ Tx @ Rz @ Tz


def fk_hand(q: np.ndarray) -> np.ndarray:
    """
    TODO(T3.5): T_base_hand for joint angles q (7,). Chain the seven DH links, then the flange
    and the hand rotation about z. Must match MuJoCo body 'hand' to < 1e-6.
    """

    # from ./robots/franka_emika_panda/panda.xml
    A     = [0,     0,         0,        0.0825,   -0.0825,  0,        0.088   ]
    D     = [0.333, 0,         0.316,    0,        0.384,    0,        0       ]
    ALPHA = [0,     -np.pi/2,  np.pi/2,  np.pi/2,  -np.pi/2, np.pi/2,  np.pi/2 ]
    #        joint.1  joint.2   joint.3   joint.4   joint.5   joint.6   joint.7


    # concatenate all 7 links
    T = np.eye(4)
    for i in range(7):
        T = T @ dh_transform(A[i], D[i], ALPHA[i], q[i])

    # flange + hand
    T_flange_hand = make_T(rot_z(HAND_YAW), np.array([0, 0, D_FLANGE]))
    T = T @ T_flange_hand

    return T

def camera_pose(q: np.ndarray, T_hand_cam: np.ndarray) -> np.ndarray:
    """TODO(T3.6): T_base_cam of the eye-in-hand camera for joint angles q."""

    return fk_hand(q) @ T_hand_cam


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """TODO(T3.7): apply T to an (N, 3) array of points, return (N, 3)."""

    # extract R and t
    R = T[:3, :3]
    t = T[:3, 3]

    return P @ R.T + t


def backproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """TODO(T3.8): pixel (u, v) with depth z (along the optical axis) -> 3D point in the camera frame."""

    # K = [[fx, 0, cx],
    #      [0, fy, cy],
    #      [0, 0, 1]]

    fx = K[0,0]
    fy = K[1,1]
    cx = K[0,2]
    cy = K[1,2]

    x = (u - cx) * z / fx

    y = (v - cy) * z / fy


    return np.array([x,y,z])
    


def backproject_depth(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    TODO(T3.9): back-project all pixels with depth > 0 (and mask, if given).
    Returns (points_cam (N,3), pixels_uv (N,2)).
    """

    valid = depth > 0

    if mask is not None:
        valid = valid & mask

    # intrinsic
    fx = K[0,0]
    fy = K[1,1]
    cx = K[0,2]
    cy = K[1,2]

    v, u = np.nonzero(valid)

    z  = depth[v, u]

    x = (u - cx) * z / fx

    y = (v - cy) * z / fy

    points_cam = np.stack([x, y, z], axis=1)
    pixels_uv = np.stack([u, v], axis=1)

    return points_cam, pixels_uv



def project(p_cam: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    """TODO(T3.10): 3D point in camera frame -> pixel (u, v)."""

    #camera frame 
    x = p_cam[0]
    y = p_cam[1]
    z = p_cam[2]

    # intrinsic
    fx = K[0,0]
    fy = K[1,1]
    cx = K[0,2]
    cy = K[1,2]

    u = fx * x / z + cx
    v = fy * y / z + cy

    return(float(u), float(v))

