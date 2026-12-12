"""The navigation environment: Magni in a static-obstacle arena (MuJoCo physics).

Typical use::

    env = MagniNavEnv(EnvConfig.from_yaml())
    raw, priv = env.reset(env.generator.generate("train", 0))
    while True:
        res = env.step(np.array([0.3, 0.0]))   # desired [v (m/s), w (rad/s)]
        image, scan = res.raw.image, res.raw.lidar
        if res.done:
            print(res.outcome); break

One :meth:`step` advances ``1 / control_hz`` seconds of simulated time
(``physics_hz / control_hz`` MuJoCo steps with the velocity servos of
``magni.xml``).  Collisions are checked after every physics step.

**What a policy may use.**  :class:`RawObservation` holds the robot's own
sensors only - front camera image, LiDAR scan and measured velocity, all from the
same simulation instant.  Everything about the goal (its position, distance or
direction) and the robot pose is *privileged*: it is returned separately as
:class:`PrivilegedState` for bookkeeping, plots and evaluation and must never
become a policy input.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import mujoco
import numpy as np

from ..actions import ActionSpec
from ..config import EnvConfig
from .camera import CameraRenderer
from .lidar import Lidar2D
from .robot import DriveController, RobotState
from .scenario import Scenario, ScenarioGenerator
from .scene_builder import ArenaLayout, MagniSceneBuilder, yaw_quat

RESET_SENTINEL = 7.0  # written to data.userdata[0]; mj_resetData() zeroes it
BASE_REST_HEIGHT = 0.0998  # from the 'home' keyframe of magni.xml


class Outcome(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    COLLISION = "collision"
    TIMEOUT = "timeout"


@dataclass
class RawObservation:
    """Sensor data of one control step - the only legal policy inputs.

    All fields describe the same simulation instant ``t``: the LiDAR scan and the
    measured velocity are read after the last physics step, and the image is
    rendered from the robot pose of that same instant.
    """

    t: float  # simulated time since the start of the episode (s)
    step: int  # control-step index inside the episode
    lidar: np.ndarray  # (num_beams,) float32 ranges (m), see Lidar2D for the beam angles
    velocity: np.ndarray  # (2,) float32 measured [v, w] (wheel encoders + gyro)
    # Renders the front-camera image on demand (None if the env has no camera).  Lazy, so
    # control steps on which nobody needs the image cost no rendering.
    image_fn: Callable[[], np.ndarray] | None = field(default=None, repr=False, compare=False)

    @property
    def has_image(self) -> bool:
        return self.image_fn is not None

    @property
    def image(self) -> np.ndarray | None:
        """``(H, W, 3)`` uint8 RGB front-camera image (rendered at first access, then cached)."""
        if self.image_fn is None:
            return None
        if "_image" not in self.__dict__:
            self.__dict__["_image"] = self.image_fn()
        return self.__dict__["_image"]


@dataclass(frozen=True)
class PrivilegedState:
    """Ground truth of one control step.  NEVER a policy input.

    Use it for episode metadata, trajectory plots and evaluation only.
    """

    pose: np.ndarray  # (3,) world [x, y, yaw]
    goal: np.ndarray  # (2,) world position of the target goal
    goal_rel: np.ndarray  # (2,) target goal in the robot frame (x forward, y left)
    distance_to_goal: float  # m, robot axle centre -> target
    target: int  # index of the target in scenario.goals
    at_goal: int  # index of the goal candidate whose success disc contains the robot, -1 if none

    def to_dict(self) -> dict[str, Any]:
        return {"pose": self.pose.tolist(), "goal": self.goal.tolist(), "goal_rel": self.goal_rel.tolist(),
                "distance_to_goal": self.distance_to_goal, "target": self.target, "at_goal": self.at_goal}


@dataclass
class StepResult:
    raw: RawObservation
    privileged: PrivilegedState
    terminated: bool
    truncated: bool
    outcome: Outcome
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class EpisodeFinishedError(RuntimeError):
    pass


class MagniNavEnv:
    """Reproducible visual navigation to coloured goals among static obstacles."""

    def __init__(
        self,
        env_cfg: EnvConfig | None = None,
        *,
        generator: ScenarioGenerator | None = None,
        sensor_noise: bool = True,
        camera: bool = True,
    ) -> None:
        self.cfg = env_cfg or EnvConfig.from_yaml()
        self.generator = generator or ScenarioGenerator(self.cfg)
        self.sensor_noise = sensor_noise

        self.model, self.handles = MagniSceneBuilder(self.cfg).build()
        self.data = mujoco.MjData(self.model)
        self.layout = ArenaLayout(self.model, self.handles)
        self.lidar = Lidar2D(self.model, self.handles.lidar_site, self.cfg.lidar)
        self.controller = DriveController(self.cfg.robot, self.cfg.control, self.handles)
        self.robot = RobotState(self.handles, self.controller.kin)
        cam = self.cfg.camera
        self.camera: CameraRenderer | None = (
            CameraRenderer(self.model, self.handles, cam.width, cam.height) if camera else None)
        self.action_spec = ActionSpec.from_control(self.cfg.control)

        dt = self.model.opt.timestep
        if abs(dt * self.cfg.control.physics_hz - 1.0) > 1e-6:
            raise ValueError(f"magni.xml timestep {dt} s does not match control.physics_hz "
                             f"{self.cfg.control.physics_hz}")
        ratio = self.cfg.control_dt / dt
        self.n_substeps = int(round(ratio))
        if abs(ratio - self.n_substeps) > 1e-6:
            raise ValueError("control period must be an integer multiple of the physics timestep")

        self._is_robot = np.zeros(self.model.ngeom, dtype=bool)
        self._is_robot[self.handles.robot_geoms] = True
        self._is_obstacle = np.zeros(self.model.ngeom, dtype=bool)
        self._is_obstacle[self.handles.obstacle_geoms] = True

        self.scenario: Scenario | None = None
        self._rng = np.random.default_rng(0)
        self._last_raw: RawObservation | None = None
        self._reset_counters()

    # ------------------------------------------------------------ properties
    @property
    def control_dt(self) -> float:
        return self.cfg.control_dt

    @property
    def control_hz(self) -> float:
        return self.cfg.control.control_hz

    @property
    def time(self) -> float:
        return self._step_count * self.control_dt

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def outcome(self) -> Outcome:
        return self._outcome

    @property
    def done(self) -> bool:
        return self._outcome != Outcome.RUNNING

    @property
    def lidar_angles(self) -> np.ndarray:
        """Beam angles (rad, robot frame, CCW, 0 = ahead) of ``RawObservation.lidar``."""
        return self.lidar.angles.copy()

    @property
    def last_observation(self) -> RawObservation:
        """Sensor data of the current instant (after the last reset/step)."""
        if self._last_raw is None:
            raise RuntimeError("call reset() first")
        return self._last_raw

    def pose(self) -> np.ndarray:
        return self.robot.pose(self.data)

    def distance_to_goal(self) -> float:
        x, y, _ = self.pose()
        return math.hypot(self.scenario.goal[0] - x, self.scenario.goal[1] - y)

    # ---------------------------------------------------------------- reset
    def _reset_counters(self) -> None:
        self._step_count = 0
        self._outcome = Outcome.RUNNING
        self._path_length = 0.0
        self._min_clearance = np.inf
        self._collisions = 0
        self._last_pos: np.ndarray | None = None

    def reset(self, scenario: Scenario | None = None, *, split: str = "train", index: int = 0,
              variant: int = 0) -> tuple[RawObservation, PrivilegedState]:
        """Start an episode in ``scenario`` (or generate ``split/index/variant``)."""
        if scenario is None:
            scenario = self.generator.generate(split, index, variant)
        self.scenario = scenario
        self.layout.apply(self.data, scenario)
        if self.camera is not None:
            self.camera.set_scenario(scenario)
        x, y, yaw = scenario.start
        self.model.qpos0[0:3] = (x, y, BASE_REST_HEIGHT)
        self.model.qpos0[3:7] = yaw_quat(yaw)
        mujoco.mj_resetData(self.model, self.data)
        self.data.userdata[0] = RESET_SENTINEL
        self.controller.reset()
        mujoco.mj_forward(self.model, self.data)
        # sensor-noise stream: deterministic per episode, independent of the layout stream
        if scenario.salt == self.generator.salt and scenario.split in self.cfg.splits:
            self._rng = self.generator.rng_for(scenario.split, scenario.index, stream=1,
                                               variant=scenario.variant)
        else:
            self._rng = np.random.default_rng(scenario.index)
        self._reset_counters()
        self._last_pos = self.data.qpos[0:2].copy()
        raw = self._observe()
        self._min_clearance = float(raw.lidar.min())
        return raw, self.privileged()

    def external_reset_detected(self) -> bool:
        """True if something else (e.g. the viewer's *Reset* button) called mj_resetData."""
        return self.data.userdata[0] != RESET_SENTINEL

    # ---------------------------------------------------------------- sensing
    def _observe(self) -> RawObservation:
        pose = self.pose()
        rng = self._rng if self.sensor_noise else None
        raw = RawObservation(
            t=round(self.time, 9), step=self._step_count,
            lidar=self.lidar.scan(self.data, rng).astype(np.float32),
            velocity=self.robot.measured_velocity(self.data).astype(np.float32),
            image_fn=self._image_fn(pose) if self.camera is not None else None,
        )
        self._last_raw = raw
        return raw

    def _image_fn(self, pose: np.ndarray) -> Callable[[], np.ndarray]:
        cam, scenario, pose = self.camera, self.scenario, pose.copy()

        def render() -> np.ndarray:
            if cam._scenario is not scenario:  # env was reset in between
                cam.set_scenario(scenario)
            return cam.render(pose)

        return render

    def privileged(self) -> PrivilegedState:
        """Ground truth of the current instant (never a policy input)."""
        sc = self.scenario
        pose = self.pose()
        gx, gy = sc.goal
        dx, dy = gx - pose[0], gy - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        tol = self.cfg.episode.goal_tolerance
        at = [k for k, g in enumerate(sc.goals) if math.hypot(g.x - pose[0], g.y - pose[1]) <= tol]
        return PrivilegedState(
            pose=pose, goal=np.array([gx, gy]), goal_rel=np.array([c * dx + s * dy, -s * dx + c * dy]),
            distance_to_goal=math.hypot(dx, dy), target=sc.target, at_goal=at[0] if at else -1)

    def robot_obstacle_contact(self) -> bool:
        n = self.data.ncon
        if n == 0:
            return False
        g = self.data.contact.geom[:n]
        a, b = g[:, 0], g[:, 1]
        hit = (self._is_robot[a] & self._is_obstacle[b]) | (self._is_robot[b] & self._is_obstacle[a])
        return bool(hit.any())

    # ---------------------------------------------------------------- step
    def step(self, action: np.ndarray) -> StepResult:
        """Apply the desired body velocity ``[v, w]`` for one control period."""
        if self.scenario is None:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise EpisodeFinishedError("episode finished; call reset()")
        executed = self.action_spec.clip(action)
        self.controller.apply(self.data, executed)
        collided = False
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            if not collided and self.robot_obstacle_contact():
                collided = True
        self._step_count += 1
        pos = self.data.qpos[0:2].copy()
        self._path_length += float(np.linalg.norm(pos - self._last_pos))
        self._last_pos = pos
        if collided:
            self._collisions += 1

        raw = self._observe()
        priv = self.privileged()
        self._min_clearance = min(self._min_clearance, float(raw.lidar.min()))
        terminated = truncated = False
        if collided and self.cfg.episode.terminate_on_collision:
            self._outcome, terminated = Outcome.COLLISION, True
        elif priv.distance_to_goal <= self.cfg.episode.goal_tolerance:
            self._outcome, terminated = Outcome.SUCCESS, True
        elif self.time >= self.scenario.time_limit - 1e-9:
            self._outcome, truncated = Outcome.TIMEOUT, True
        info = {
            "time": self.time,
            "executed_action": executed,
            "ramped_command": self.controller.last_command.copy(),
            "collision": collided,
            "num_collisions": self._collisions,
            "path_length": self._path_length,
            "min_clearance": self._min_clearance,
        }
        return StepResult(raw, priv, terminated, truncated, self._outcome, info)

    def episode_summary(self) -> dict[str, Any]:
        return {
            "outcome": self._outcome.value,
            "time": self.time,
            "steps": self._step_count,
            "path_length": self._path_length,
            "min_clearance": self._min_clearance,
            "num_collisions": self._collisions,
            "final_distance": self.distance_to_goal() if self.scenario else math.nan,
        }

    def close(self) -> None:
        if self.camera is not None:
            self.camera.close()
