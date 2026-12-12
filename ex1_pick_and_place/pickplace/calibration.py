"""T1.1 - Camera / gripper calibration constants.

Frames (all right-handed):
  base   : robot base frame. z is up, table plane z = 0.
  hand   : MuJoCo body "hand" of the Franka Emika Panda. z points from the flange towards the
           fingertips, the fingers open/close along hand-y.
  tcp    : tool centre point between the finger pads: hand frame translated by 0.1034 m along z.
"""
from __future__ import annotations

import math

import numpy as np

TCP_OFFSET = 0.1034  # m, hand -> tcp along hand z (from Franka's published TCP)
T_HAND_TCP = np.eye(4)
T_HAND_TCP[2, 3] = TCP_OFFSET

GRIPPER_MAX_WIDTH = 0.08  # m, fully open finger gap (2 x 0.04 m slide travel)

# Camera mounted beside the hand (+x). MuJoCo's `xyaxes` defines the camera's +x and +y axes
# in the hand frame; +z follows from their right-handed cross product. The camera looks along -z.
# CAM_POS_IN_HAND = np.array([0.065, 0.0, 0.040])
# CAM_TILT = math.radians(15.0)

# _s, _c = math.sin(CAM_TILT), math.cos(CAM_TILT)
# _x_cv = np.array([0.0, 1.0, 0.0])
# _y_cv = np.array([_c, 0.0, _s])
# _z_cv = np.cross(_x_cv, _y_cv)
# R_HAND_CAM = np.stack([_x_cv, _y_cv, _z_cv], axis=1)  # columns = cam axes in hand frame
# T_HAND_CAM = np.eye(4)
# T_HAND_CAM[:3, :3] = R_HAND_CAM
# T_HAND_CAM[:3, 3] = CAM_POS_IN_HAND

CAM_POS_IN_HAND = np.array([0.065, 0.0, 0.040])
CAM_TILT = math.radians(15.0)

_s, _c = math.sin(CAM_TILT), math.cos(CAM_TILT)
_x_cv = np.array([0.0, 1.0, 0.0])
_y_cv = np.array([-_c, 0.0, -_s])
_z_cv = np.cross(_x_cv, _y_cv)
R_HAND_CAM = np.stack([_x_cv, _y_cv, _z_cv], axis=1)  # columns = cam axes in hand frame
T_HAND_CAM = np.eye(4)
T_HAND_CAM[:3, :3] = R_HAND_CAM
T_HAND_CAM[:3, 3] = CAM_POS_IN_HAND


def intrinsics(width: int, height: int, fovy_deg: float) -> np.ndarray:
    """Pinhole K (no distortion). fx = fy, principal point at the image centre."""
    fy = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    return np.array([[fy, 0.0, (width - 1) / 2.0], [0.0, fy, (height - 1) / 2.0], [0.0, 0.0, 1.0]])
