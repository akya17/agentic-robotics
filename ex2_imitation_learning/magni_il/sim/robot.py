"""Low-level control of the Magni differential-drive base (provided infrastructure).

Pipeline for one control step::

    desired (v, w)  --clip-->  --acceleration ramp-->  --inverse kinematics-->
    wheel speeds  --desaturate to actuator limits-->  data.ctrl  (velocity servos)

Students never touch this module: policies and the human both output desired
body velocities, exactly like ``cmd_vel`` on the real robot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ..actions import ActionSpec
from ..config import ControlConfig, RobotConfig
from .scene_builder import SceneHandles


@dataclass(frozen=True)
class DiffDriveKinematics:
    wheel_radius: float
    track_width: float

    def inverse(self, v: float, w: float) -> tuple[float, float]:
        """Body velocity (m/s, rad/s) -> wheel angular velocities (rad/s)."""
        half = self.track_width / 2.0
        return (v - w * half) / self.wheel_radius, (v + w * half) / self.wheel_radius

    def forward(self, w_left: float, w_right: float) -> tuple[float, float]:
        """Wheel angular velocities (rad/s) -> body velocity (m/s, rad/s)."""
        r = self.wheel_radius
        return r * (w_left + w_right) / 2.0, r * (w_right - w_left) / self.track_width


class RateLimiter:
    """Symmetric acceleration limit applied to the commanded body velocity."""

    def __init__(self, accel_v: float, accel_w: float, dt: float) -> None:
        self.max_dv = accel_v * dt
        self.max_dw = accel_w * dt
        self.state = np.zeros(2)

    def reset(self, value: np.ndarray | None = None) -> None:
        self.state = np.zeros(2) if value is None else np.asarray(value, dtype=np.float64).copy()

    def __call__(self, target: np.ndarray) -> np.ndarray:
        delta = np.asarray(target, dtype=np.float64) - self.state
        delta[0] = np.clip(delta[0], -self.max_dv, self.max_dv)
        delta[1] = np.clip(delta[1], -self.max_dw, self.max_dw)
        self.state = self.state + delta
        return self.state.copy()


class DriveController:
    """Turns desired body velocities into wheel velocity-servo set points."""

    def __init__(self, robot: RobotConfig, control: ControlConfig, handles: SceneHandles) -> None:
        self.kin = DiffDriveKinematics(robot.wheel_radius, robot.track_width)
        # inverse kinematics use the calibrated effective track width (see configs/env.yaml)
        self.ik = DiffDriveKinematics(robot.wheel_radius, robot.effective_track_width)
        self.spec = ActionSpec.from_control(control)
        self.max_wheel = robot.max_wheel_speed
        self.limiter = RateLimiter(control.accel_v, control.accel_w, 1.0 / control.control_hz)
        self.h = handles
        self.last_command = np.zeros(2)  # after clip + ramp

    def reset(self) -> None:
        self.limiter.reset()
        self.last_command = np.zeros(2)

    def apply(self, data: mujoco.MjData, action: np.ndarray) -> np.ndarray:
        """Write wheel set points for ``action`` and return the ramped body command."""
        cmd = self.limiter(self.spec.clip(action))
        wl, wr = self.ik.inverse(float(cmd[0]), float(cmd[1]))
        peak = max(abs(wl), abs(wr))
        if peak > self.max_wheel:  # preserve curvature while desaturating
            wl, wr = wl * self.max_wheel / peak, wr * self.max_wheel / peak
        data.ctrl[self.h.left_actuator] = wl
        data.ctrl[self.h.right_actuator] = wr
        self.last_command = cmd
        return cmd


class RobotState:
    """Convenience accessors for the robot's pose and measured velocities."""

    def __init__(self, handles: SceneHandles, kin: DiffDriveKinematics) -> None:
        self.h = handles
        self.kin = kin

    @staticmethod
    def yaw_from_quat(q: np.ndarray) -> float:
        w, x, y, z = q
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def pose(self, data: mujoco.MjData) -> np.ndarray:
        """World pose ``[x, y, yaw]`` of the base (axle centre)."""
        x, y = data.qpos[0], data.qpos[1]
        return np.array([x, y, self.yaw_from_quat(data.qpos[3:7])])

    def measured_velocity(self, data: mujoco.MjData) -> np.ndarray:
        """``[v, w]`` from wheel encoders (v) and the IMU gyro (w), like on the real robot."""
        wl = float(self.h.sensor(data, "left_wheel_vel")[0])
        wr = float(self.h.sensor(data, "right_wheel_vel")[0])
        v, _ = self.kin.forward(wl, wr)
        w = float(self.h.sensor(data, "imu_gyro")[2])
        return np.array([v, w])

    def sonar(self, data: mujoco.MjData) -> np.ndarray:
        vals = np.array([self.h.sensor(data, f"sonar_{i}")[0] for i in range(5)])
        return np.where(vals < 0, 4.0, vals)  # -1 means "no echo" in MuJoCo
