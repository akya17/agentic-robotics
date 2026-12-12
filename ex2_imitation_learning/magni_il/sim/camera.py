"""Front RGB camera rendered from the robot *pose* (provided infrastructure).

Images are a pure function of ``(scenario, x, y, yaw)``: the renderer keeps its own
:class:`mujoco.MjData`, places the robot at the given planar pose on the floor and renders the
``front_camera`` of the scene.

* offline, to render images for recorded demonstrations from their stored poses
  (``magni_il.data.images``) - so camera settings can be changed after data collection, exactly like
  the LiDAR downsampling; and
* online, by the environment/evaluator for camera-based policies, so training and test images are
  produced identically.

Headless machines need an off-screen OpenGL backend: set ``MUJOCO_GL=egl`` (GPU) or
``MUJOCO_GL=osmesa`` (software, e.g. Docker/Gradescope) *before* Python imports ``mujoco``. Desktop
sessions work with the default (GLFW).
"""
from __future__ import annotations

import mujoco
import numpy as np

from .scene_builder import (ArenaLayout, FRONT_CAMERA, GROUP_FLOOR, GROUP_MARKER, GROUP_OBSTACLE,
                            SceneHandles, yaw_quat)
from .scenario import Scenario

WARMUP_RENDERS = 1  # discarded scene updates before the rendered one
BASE_REST_HEIGHT = 0.0998  # 'home' keyframe height of magni.xml (same as env.py)
VISIBLE_GROUPS = (GROUP_OBSTACLE, GROUP_FLOOR, GROUP_MARKER)  # obstacles, floor, goal flag, robot


def _preload_llvm_users() -> None:
    """Load PyTorch's compiler stack (Triton, bundles LLVM) *before* any OpenGL context.

    Mesa's software renderer (llvmpipe, used by ``MUJOCO_GL=osmesa`` and by GPU-less
    desktops) also loads LLVM; if Triton is imported afterwards - e.g. lazily by
    torchvision/open_clip - the process segfaults.  Importing it first is safe.
    """
    try:
        import torch._dynamo  # noqa: F401  (imports triton when it is installed)
    except Exception:  # noqa: BLE001 - torch missing or a build without dynamo: nothing to do
        pass


class CameraRenderer:
    """Renders ``(H, W, 3)`` uint8 RGB images of the front camera."""

    def __init__(self, model: mujoco.MjModel, handles: SceneHandles, width: int, height: int) -> None:
        if not (16 <= width <= model.vis.global_.offwidth and 16 <= height <= model.vis.global_.offheight):
            raise ValueError(f"camera resolution {width}x{height} outside [16, offscreen buffer size]")
        self.model = model
        self.width, self.height = int(width), int(height)
        self.data = mujoco.MjData(model)  # private: never touches the simulation state
        self.layout = ArenaLayout(model, handles)
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, FRONT_CAMERA)
        if self.camera_id < 0:
            raise RuntimeError(f"model has no camera named {FRONT_CAMERA!r}")
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        for g in VISIBLE_GROUPS:
            self.option.geomgroup[g] = 1
        self.option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self._renderer: mujoco.Renderer | None = None
        self._scenario: Scenario | None = None
        self._fresh = True  # next render follows a scenario change

    @property
    def renderer(self) -> mujoco.Renderer:
        if self._renderer is None:  # created lazily: needs an OpenGL context
            _preload_llvm_users()
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
            flags = self._renderer.scene.flags
            flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        return self._renderer

    def set_scenario(self, scenario: Scenario) -> None:
        """Place obstacles/goal of ``scenario`` (model sizes + this renderer's mocap state)."""
        self.layout.apply(self.data, scenario)
        self._scenario = scenario
        self._fresh = True

    def render(self, pose: np.ndarray) -> np.ndarray:
        """Image seen from planar pose ``[x, y, yaw]`` (call :meth:`set_scenario` first)."""
        if self._scenario is None:
            raise RuntimeError("call set_scenario() before render()")
        d, m = self.data, self.model
        d.qpos[:] = m.qpos0
        d.qpos[0:3] = (float(pose[0]), float(pose[1]), BASE_REST_HEIGHT)
        d.qpos[3:7] = yaw_quat(float(pose[2]))
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        r = self.renderer
        # The scene built by update_scene (shadow/light state) depends on the previous call, so
        # the first update after a pose or scenario change is history-dependent.  Discarded
        # warm-up passes make the image a pure function of (scenario, pose), as the offline
        # re-rendering path requires.
        for _ in range(WARMUP_RENDERS):
            r.update_scene(d, camera=self.camera_id, scene_option=self.option)
        r.update_scene(d, camera=self.camera_id, scene_option=self.option)
        self._fresh = False
        return r.render().copy()

    def render_many(self, poses: np.ndarray) -> np.ndarray:
        return np.stack([self.render(p) for p in np.asarray(poses)]) if len(poses) else \
            np.zeros((0, self.height, self.width, 3), np.uint8)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
