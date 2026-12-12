"""Build the MuJoCo model: unmodified ``magni.xml`` + arena + obstacle pool + LiDAR.

The model topology is fixed for a whole session so that one passive viewer can
show many scenarios.  Obstacles and goal markers are *pools* of mocap bodies.
:class:`ArenaLayout` re-positions, re-sizes and re-colours pool members for a
given :class:`~magni_il.sim.scenario.Scenario` and hides unused ones.

Because geom sizes change at run time we keep the derived quantities that the
collision pipeline and the ray caster rely on (``geom_rbound``, ``geom_aabb``)
consistent, and disable the BVH mid-phase whose bounding volumes are computed
once at compile time (it is not needed for a scene of this size).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..config import EnvConfig
from ..paths import MAGNI_DIR, MAGNI_XML
from .scenario import GoalMarker, Obstacle, Scenario

#: geom group conventions (the LiDAR only sees group 0)
GROUP_OBSTACLE = 0
GROUP_FLOOR = 1
GROUP_MARKER = 2
GROUP_HIDDEN = 5

ARENA_WALL_THICKNESS = 0.10
ARENA_WALL_HALF_HEIGHT = 0.30
HIDDEN_POS = np.array([0.0, 0.0, -5.0])
LIDAR_MESHES = [f"ur_c1_lidar__{i}" for i in range(5)]
ROBOT_ROOT_BODY = "base"
FRONT_CAMERA = "front_camera"


def _parts_manifest() -> dict:
    with open(MAGNI_DIR / "assets" / "parts" / "manifest.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class SceneHandles:
    """Integer ids of everything the simulation needs to address quickly."""

    base_body: int
    lidar_site: int
    goal_bodies: list[int]  # goal-marker pool
    goal_color_geoms: list[list[int]]  # per goal body: the geoms coloured like the goal (disc, flag)
    wall_bodies: list[int]
    box_bodies: list[int]
    cyl_bodies: list[int]
    body_to_mocap: dict[int, int]
    body_to_geom: dict[int, int]
    robot_geoms: np.ndarray  # collision geoms of the robot
    obstacle_geoms: np.ndarray  # all pool geoms (walls + boxes + cylinders)
    left_actuator: int
    right_actuator: int
    sensor_adr: dict[str, tuple[int, int]] = field(default_factory=dict)

    def sensor(self, data: mujoco.MjData, name: str) -> np.ndarray:
        adr, dim = self.sensor_adr[name]
        return data.sensordata[adr : adr + dim]


class MagniSceneBuilder:
    """Compiles the navigation scene around the unmodified Magni MJCF."""

    def __init__(self, env_cfg: EnvConfig) -> None:
        self.cfg = env_cfg

    def build(self) -> tuple[mujoco.MjModel, SceneHandles]:
        spec = mujoco.MjSpec.from_file(str(MAGNI_XML))
        spec.modelname = "magni_navigation"
        spec.nuserdata = 1  # holds the reset sentinel (see MagniNavEnv)
        self._add_visual_settings(spec)
        self._add_lidar(spec)
        self._add_front_camera(spec)
        self._add_floor_and_lights(spec)
        self._add_pool(spec)
        self._add_goals(spec)
        model = spec.compile()
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        return model, self._collect_handles(model)

    # ----------------------------------------------------------- pieces
    def _add_visual_settings(self, spec: mujoco.MjSpec) -> None:
        vis = spec.visual
        vis.global_.offwidth = 1280
        vis.global_.offheight = 960
        vis.global_.azimuth = 120
        vis.global_.elevation = -45
        # Soft, bright, mostly shadow-free base light; the directional "sun" below adds the shadows.
        vis.headlight.diffuse = [0.35, 0.35, 0.35]
        vis.headlight.ambient = [0.45, 0.45, 0.45]
        vis.headlight.specular = [0.0, 0.0, 0.0]
        vis.quality.shadowsize = 4096
        vis.quality.offsamples = 8  # multisample anti-aliasing of off-screen (camera) renders
        vis.quality.numslices = 64  # smoother cylinders (flag, pole, obstacles)
        vis.map.shadowclip = 1.0
        vis.map.shadowscale = 0.6
        vis.map.znear = 0.01
        spec.stat.center = [0.0, 0.0, 0.3]
        spec.stat.extent = 6.0
        spec.add_texture(
            name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.35, 0.58, 0.88], rgb2=[0.86, 0.92, 0.98], width=512, height=3072,
        )
        spec.add_texture(
            name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
            rgb1=[0.62, 0.64, 0.62], rgb2=[0.54, 0.56, 0.54], markrgb=[0.86, 0.87, 0.86],
            width=1024, height=1024,
        )
        mat = spec.add_material(name="groundplane", texuniform=True, texrepeat=[2, 2], reflectance=0.0,
                                specular=0.0, shininess=0.0)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"

    def _add_lidar(self, spec: mujoco.MjSpec) -> None:
        base = spec.body(ROBOT_ROOT_BODY)
        mx, my, mz = self.cfg.robot.lidar_mount
        body = base.add_body(name="lidar", pos=[mx, my, mz - 0.025])
        for name in LIDAR_MESHES:
            spec.add_mesh(name=name, file=f"parts/{name}.stl",
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=0, conaffinity=0,
                          group=GROUP_MARKER, density=0.0, rgba=[0.12, 0.12, 0.14, 1.0])
        body.mass = 0.01
        body.inertia = [1e-6, 1e-6, 1e-6]
        body.explicitinertial = True
        body.add_site(name="lidar_site", pos=[0.0, 0.0, 0.025], size=[0.01, 0, 0],
                      rgba=[1.0, 0.2, 0.2, 0.0])

    def _add_front_camera(self, spec: mujoco.MjSpec) -> None:
        """Forward-looking RGB camera; MuJoCo cameras look along their -z axis."""
        cam = self.cfg.camera
        p = math.radians(cam.pitch_deg)
        spec.body(ROBOT_ROOT_BODY).add_camera(
            name=FRONT_CAMERA, pos=list(cam.mount), fovy=cam.fovy_deg,
            xyaxes=[0.0, -1.0, 0.0, math.sin(p), 0.0, math.cos(p)])

    def _add_floor_and_lights(self, spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                    material="groundplane", group=GROUP_FLOOR)
        # key light: angled so obstacles and the flag cast readable shadows on the floor
        wb.add_light(name="sun", pos=[0, 0, 6.0], dir=[-0.35, -0.25, -1.0], castshadow=True,
                     type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.55, 0.55, 0.52],
                     specular=[0.0, 0.0, 0.0])
        # fill light from the opposite side keeps shaded faces (walls, obstacles) visible
        wb.add_light(name="fill", pos=[0, 0, 6.0], dir=[0.45, 0.35, -0.7], castshadow=False,
                     type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.28, 0.28, 0.30],
                     specular=[0.0, 0.0, 0.0])
        wb.add_camera(name="overhead", pos=[0.0, 0.0, 11.5], quat=[1, 0, 0, 0], fovy=45)
        base = spec.body(ROBOT_ROOT_BODY)
        base.add_camera(name="chase", pos=[-2.4, 0.0, 1.6], xyaxes=[0, -1, 0, 0.55, 0, 0.83],
                        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM)

    def _add_pool_body(self, spec: mujoco.MjSpec, name: str, gtype: mujoco.mjtGeom) -> None:
        body = spec.worldbody.add_body(name=name, mocap=True, pos=HIDDEN_POS.tolist())
        size = [0.1, 0.1, 0.1] if gtype == mujoco.mjtGeom.mjGEOM_BOX else [0.1, 0.1, 0.0]
        body.add_geom(name=f"{name}_geom", type=gtype, size=size, group=GROUP_HIDDEN,
                      contype=0, conaffinity=0, rgba=[0.8, 0.5, 0.3, 0.0])

    def _add_pool(self, spec: mujoco.MjSpec) -> None:
        for side in ("north", "south", "east", "west"):
            self._add_pool_body(spec, f"arena_wall_{side}", mujoco.mjtGeom.mjGEOM_BOX)
        for i in range(self.cfg.max_boxes - 4):
            self._add_pool_body(spec, f"obs_box_{i:02d}", mujoco.mjtGeom.mjGEOM_BOX)
        for i in range(self.cfg.max_cylinders):
            self._add_pool_body(spec, f"obs_cyl_{i:02d}", mujoco.mjtGeom.mjGEOM_CYLINDER)

    def _add_goals(self, spec: mujoco.MjSpec) -> None:
        tol = self.cfg.episode.goal_tolerance
        g = self.cfg.goals
        common = dict(contype=0, conaffinity=0, group=GROUP_MARKER)
        for k in range(self.cfg.max_goals):
            body = spec.worldbody.add_body(name=f"goal_{k}", mocap=True, pos=HIDDEN_POS.tolist())
            body.add_geom(name=f"goal_{k}_disc", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[tol, 0.002, 0],
                          pos=[0, 0, 0.008], rgba=[0.5, 0.5, 0.5, 0.35], **common)
            body.add_geom(name=f"goal_{k}_pole", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[g.pole_radius, g.flag_height / 2, 0], pos=[0, 0, g.flag_height / 2],
                          rgba=[0.9, 0.9, 0.9, 1.0], **common)
            # a vertical cylinder looks the same from every direction (camera)
            body.add_geom(name=f"goal_{k}_flag", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[g.flag_radius, 0.10, 0], pos=[0, 0, g.flag_height],
                          rgba=[0.5, 0.5, 0.5, 1.0], **common)

    # ----------------------------------------------------------- handles
    def _collect_handles(self, model: mujoco.MjModel) -> SceneHandles:
        def bid(name: str) -> int:
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

        base = bid(ROBOT_ROOT_BODY)
        walls = [bid(f"arena_wall_{s}") for s in ("north", "south", "east", "west")]
        boxes = [bid(f"obs_box_{i:02d}") for i in range(self.cfg.max_boxes - 4)]
        cyls = [bid(f"obs_cyl_{i:02d}") for i in range(self.cfg.max_cylinders)]
        pool = walls + boxes + cyls
        body_to_geom = {b: int(model.body_geomadr[b]) for b in pool}
        goals = [bid(f"goal_{k}") for k in range(self.cfg.max_goals)]
        body_to_mocap = {b: int(model.body_mocapid[b]) for b in pool + goals}

        def gid(name: str) -> int:
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

        robot_geoms = [
            g for g in range(model.ngeom)
            if model.body_rootid[model.geom_bodyid[g]] == base
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        sensor_adr = {}
        for i in range(model.nsensor):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            sensor_adr[name] = (int(model.sensor_adr[i]), int(model.sensor_dim[i]))
        return SceneHandles(
            base_body=base,
            lidar_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar_site"),
            goal_bodies=goals,
            goal_color_geoms=[[gid(f"goal_{k}_disc"), gid(f"goal_{k}_flag")] for k in range(self.cfg.max_goals)],
            wall_bodies=walls,
            box_bodies=boxes,
            cyl_bodies=cyls,
            body_to_mocap=body_to_mocap,
            body_to_geom=body_to_geom,
            robot_geoms=np.array(sorted(robot_geoms), dtype=np.int32),
            obstacle_geoms=np.array(sorted(body_to_geom.values()), dtype=np.int32),
            left_actuator=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_wheel"),
            right_actuator=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_wheel"),
            sensor_adr=sensor_adr,
        )


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


class ArenaLayout:
    """Applies a :class:`Scenario` to a compiled model (in place, no recompilation)."""

    def __init__(self, model: mujoco.MjModel, handles: SceneHandles) -> None:
        self.model = model
        self.h = handles

    def _place(self, data: mujoco.MjData, body: int, pos: np.ndarray, quat: np.ndarray) -> None:
        self.model.body_pos[body] = pos
        self.model.body_quat[body] = quat
        mid = self.h.body_to_mocap[body]
        data.mocap_pos[mid] = pos
        data.mocap_quat[mid] = quat

    def _set_geom(self, data: mujoco.MjData, body: int, gtype: str, size: tuple[float, ...],
                  pos: np.ndarray, yaw: float, rgba: tuple[float, ...]) -> None:
        m, g = self.model, self.h.body_to_geom[body]
        if gtype == "cylinder":
            r, hz = size
            m.geom_size[g] = (r, hz, 0.0)
            m.geom_aabb[g] = (0.0, 0.0, 0.0, r, r, hz)
            m.geom_rbound[g] = math.hypot(r, hz)
        else:
            sx, sy, sz = size
            m.geom_size[g] = (sx, sy, sz)
            m.geom_aabb[g] = (0.0, 0.0, 0.0, sx, sy, sz)
            m.geom_rbound[g] = math.sqrt(sx * sx + sy * sy + sz * sz)
        m.geom_rgba[g] = rgba
        m.geom_group[g] = GROUP_OBSTACLE
        m.geom_contype[g] = 1
        m.geom_conaffinity[g] = 1
        # body-level masks are pre-computed at compile time and used by the broad phase
        m.body_contype[body] = 1
        m.body_conaffinity[body] = 1
        self._place(data, body, pos, yaw_quat(yaw))

    def _hide(self, data: mujoco.MjData, body: int) -> None:
        m, g = self.model, self.h.body_to_geom[body]
        m.geom_contype[g] = 0
        m.geom_conaffinity[g] = 0
        m.body_contype[body] = 0
        m.body_conaffinity[body] = 0
        m.geom_group[g] = GROUP_HIDDEN
        m.geom_rgba[g, 3] = 0.0
        self._place(data, body, HIDDEN_POS, np.array([1.0, 0.0, 0.0, 0.0]))

    def apply(self, data: mujoco.MjData, scenario: Scenario) -> None:
        hx, hy = scenario.arena_half
        t, hz = ARENA_WALL_THICKNESS, ARENA_WALL_HALF_HEIGHT
        wall_rgba = (0.78, 0.74, 0.68, 1.0)
        walls = [
            ((hx + t, t / 2, hz), (0.0, hy + t / 2, hz)),
            ((hx + t, t / 2, hz), (0.0, -hy - t / 2, hz)),
            ((t / 2, hy + t, hz), (hx + t / 2, 0.0, hz)),
            ((t / 2, hy + t, hz), (-hx - t / 2, 0.0, hz)),
        ]
        for body, (size, pos) in zip(self.h.wall_bodies, walls):
            self._set_geom(data, body, "box", size, np.array(pos), 0.0, wall_rgba)

        boxes = [o for o in scenario.obstacles if not o.is_cylinder]
        cyls = [o for o in scenario.obstacles if o.is_cylinder]
        if len(boxes) > len(self.h.box_bodies) or len(cyls) > len(self.h.cyl_bodies):
            raise ValueError("scenario has more obstacles than the model's obstacle pool")
        for pool, obs in ((self.h.box_bodies, boxes), (self.h.cyl_bodies, cyls)):
            for i, body in enumerate(pool):
                if i < len(obs):
                    o: Obstacle = obs[i]
                    kind = "cylinder" if o.is_cylinder else "box"
                    self._set_geom(data, body, kind, o.size, np.array([o.x, o.y, o.size[-1]]),
                                   o.yaw, o.rgba)
                else:
                    self._hide(data, body)
        if len(scenario.goals) > len(self.h.goal_bodies):
            raise ValueError("scenario has more goals than the model's goal-marker pool")
        ident = np.array([1.0, 0.0, 0.0, 0.0])
        for k, body in enumerate(self.h.goal_bodies):
            if k < len(scenario.goals):
                goal: GoalMarker = scenario.goals[k]
                disc, flag = self.h.goal_color_geoms[k]
                self.model.geom_rgba[disc] = (*goal.rgba[:3], 0.35)
                self.model.geom_rgba[flag] = (*goal.rgba[:3], 1.0)
                self._place(data, body, np.array([goal.x, goal.y, 0.0]), ident)
            else:
                self._place(data, body, HIDDEN_POS, ident)
