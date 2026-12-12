"""Watching a policy drive: a video of each episode, or live in the MuJoCo viewer (provided).

Episodes run through the evaluator (:meth:`Evaluator.run_episode`), so what you
see is exactly what ``scripts/eval_policy.py`` measures: the same scenario,
instruction and sensor noise. Watching does not change the episode.

Drawn into the scene:
* the path driven so far (blue);
* the policy's latest prediction (ACT or SmolVLA chunk), drawn as the path its
  commands would drive: solid orange for the part executed before the next
  prediction, pale orange for the rest;
* a white ring around the target flag and, optionally, the LiDAR beams.

Beside it: the robot camera image, the episode details, and the commands over
the last seconds with the predicted ones ahead.

The prediction is read from the policy's ``predict_chunk`` each time the policy
calls it; a policy without ``predict_chunk`` is shown without it.
"""
from __future__ import annotations

import math
import queue
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..actions import ActionSpec
from ..sim.camera import _preload_llvm_users
from ..teleop.keys import Key
from ..teleop.overlay import SceneOverlay
from .results import EpisodeResult
from .runner import EpisodeStep, Evaluator
from .selection import PlannedEpisode

VIEWS = ("topdown", "chase")
PATH_RGBA = np.array([0.15, 0.45, 1.0, 1.0], np.float32)
PLAN_RGBA = np.array([1.0, 0.5, 0.0, 1.0], np.float32)
PLAN_REST_RGBA = np.array([1.0, 0.75, 0.4, 0.55], np.float32)
TARGET_RGBA = np.array([1.0, 1.0, 1.0, 0.95], np.float32)
PLAN_HEIGHT = 0.45  # m above the floor
MAX_PATH_SEGMENTS = 400
MAX_BEAMS = 120
HISTORY_S = 8.0  # seconds of past commands in the command plot

BANNERS = {"success": ("SUCCESS", (46, 160, 67)), "collision": ("COLLISION", (215, 58, 73)),
           "timeout": ("TIMEOUT", (230, 140, 20))}
PANEL_BG, TEXT, MUTED = (24, 26, 30), (235, 235, 235), (150, 155, 165)
PATH_RGB, PLAN_RGB, PLAN_REST_RGB = (40, 115, 255), (255, 128, 0), (255, 195, 120)


class PredictionTap:
    """Records each chunk a policy predicts (``predict_chunk``), without changing it."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy
        self.latest: tuple[int, np.ndarray] | None = None  # (step it was predicted at, chunk)
        self.count = 0
        self._had_own = "predict_chunk" in getattr(policy, "__dict__", {})
        self._original = getattr(policy, "predict_chunk", None)
        if self._original is not None:
            original = self._original

            def predict_chunk(obs, *args, **kwargs):
                chunk = original(obs, *args, **kwargs)
                self.latest = (int(getattr(obs, "step", 0)), np.array(chunk, dtype=np.float64, copy=True))
                self.count += 1
                return chunk

            policy.predict_chunk = predict_chunk

    @property
    def available(self) -> bool:
        return self._original is not None

    def reset(self) -> None:
        self.latest, self.count = None, 0

    def close(self) -> None:
        if self._original is None:
            return
        if self._had_own:
            self.policy.predict_chunk = self._original
        else:
            del self.policy.predict_chunk
        self._original = None


def executed_per_prediction(loaded: Any) -> int | None:
    """How many actions of a prediction run before the next one (``None`` = all)."""
    if loaded.kind == "act":
        ex = loaded.info.get("execution", {})
        return {"receding": ex.get("n_exec"), "temporal_ensemble": 1}.get(ex.get("mode"))
    return getattr(loaded.policy, "n_action_steps", None)


def predicted_path(pose: np.ndarray, chunk: np.ndarray, dt: float) -> np.ndarray:
    """``(len(chunk) + 1, 2)`` positions reached by driving the commands of ``chunk`` from ``pose``."""
    x, y, yaw = (float(v) for v in pose[:3])
    out = [(x, y)]
    for v, w in np.asarray(chunk, dtype=np.float64)[:, :2]:
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += w * dt
        out.append((x, y))
    return np.asarray(out)


class EpisodeTrace:
    """What has happened so far in the running episode, collected from :class:`EpisodeStep` reports."""

    def __init__(self, dt: float, executed: int | None) -> None:
        self.dt, self.executed = float(dt), executed
        self.reset()

    def reset(self) -> None:
        self.path: list[tuple[float, float] | None] = []  # None marks a jump (simulation changed between steps)
        self.poses: dict[int, np.ndarray] = {}
        self.times: list[float] = []
        self.commands: list[np.ndarray] = []
        self.step: EpisodeStep | None = None
        self.plan: tuple[int, np.ndarray, np.ndarray] | None = None  # (start step, chunk, path)
        self.predictions = 0
        self.label = ""  # banner text that replaces the outcome (set by other tools)

    def update(self, step: EpisodeStep, tap: PredictionTap | None) -> None:
        if step.event == "start":
            self.reset()
        pose = np.asarray(step.privileged.pose, dtype=np.float64)
        if step.event == "update":
            self.path.append(None)
        if step.command is not None:
            self.times.append(step.raw.t)
            self.commands.append(np.asarray(step.command, dtype=np.float64))
        self.path.append((float(pose[0]), float(pose[1])))
        self.poses[int(step.raw.step)] = pose
        self.step = step
        if tap is not None and tap.latest is not None:
            start, chunk = tap.latest
            if self.plan is None or self.plan[0] != start or self.predictions != tap.count:
                origin = self.poses.get(start, pose)
                self.plan = (start, chunk, predicted_path(origin, chunk, self.dt))
            self.predictions = tap.count

    @property
    def outcome_key(self) -> str:
        if self.step is None or not self.step.done:
            return ""
        return self.label or self.step.outcome

    def split_plan(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The predicted path as (executed part, rest)."""
        if self.plan is None:
            return None
        _, chunk, path = self.plan
        n = len(chunk) if self.executed is None else max(1, min(int(self.executed), len(chunk)))
        return path[: n + 1], path[n:]


def _tube(scn: mujoco.MjvScene, p0: tuple, p1: tuple, z: float, radius: float, rgba: np.ndarray) -> None:
    """A flat-lying capsule from ``p0`` to ``p1`` (visible in the viewer and in videos alike)."""
    if scn.ngeom >= scn.maxgeom or math.dist(p0, p1) < 1e-4:
        return
    g = scn.geoms[scn.ngeom]
    scn.ngeom += 1
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1), rgba)
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, np.array([p0[0], p0[1], z]),
                         np.array([p1[0], p1[1], z]))


def draw_scene(scn: mujoco.MjvScene, overlay: SceneOverlay, env: Any, trace: EpisodeTrace, *,
               beams: bool = False) -> None:
    """Add the path, prediction, target ring (and beams) to ``scn``."""
    step = trace.step
    if step is None:
        return
    gx, gy = step.scenario.goal
    r = env.cfg.episode.goal_tolerance + 0.05
    ring = [(gx + r * math.cos(a), gy + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 33)]
    for p0, p1 in zip(ring[:-1], ring[1:]):
        _tube(scn, p0, p1, 0.03, 0.02, TARGET_RGBA)
    pts = trace.path
    stride = max(1, len(pts) // MAX_PATH_SEGMENTS)
    kept = pts[::stride] + ([pts[-1]] if (len(pts) - 1) % stride else [])
    for p0, p1 in zip(kept[:-1], kept[1:]):
        if p0 is not None and p1 is not None:
            _tube(scn, p0, p1, 0.02, 0.025, PATH_RGBA)
    parts = trace.split_plan()
    if parts is not None:
        # drawn just above the robot, so that the robot model cannot hide it
        for path, rgba, radius, z in ((parts[1], PLAN_REST_RGBA, 0.022, PLAN_HEIGHT),
                                      (parts[0], PLAN_RGBA, 0.03, PLAN_HEIGHT + 0.01)):
            for p0, p1 in zip(path[:-1], path[1:]):
                _tube(scn, tuple(p0), tuple(p1), z, radius, rgba)
        end = parts[0][-1]
        overlay.sphere(scn, np.array([end[0], end[1], PLAN_HEIGHT + 0.01]), 0.05, PLAN_RGBA)
    if beams:
        origin, heading = env.lidar.origin_and_heading(env.data)
        ranges = step.raw.lidar
        stride = max(1, len(ranges) // MAX_BEAMS)
        overlay.draw_lidar(scn, origin, heading, env.lidar_angles[::stride], ranges[::stride],
                           env.cfg.lidar.max_range)


def set_view(cam: mujoco.MjvCamera, env: Any, view: str) -> None:
    """``topdown``: the whole arena from above; ``chase``: following the robot."""
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if view == "topdown":
        hx, hy = env.scenario.arena_half
        cam.lookat[:] = (0.0, 0.0, 0.0)
        cam.distance = 2.6 * max(hx, hy)
        cam.elevation, cam.azimuth = -89.0, 90.0
    else:
        x, y, _ = env.pose()
        cam.lookat[:] = (x, y, 0.3)
        cam.distance, cam.elevation, cam.azimuth = 4.5, -50.0, 135.0


class SceneCamera:
    """Renders the scene with the overlays into an image (for videos)."""

    def __init__(self, env: Any, size: int = 720, view: str = "topdown") -> None:
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        self.env, self.size, self.view = env, int(size), view
        self.cam = mujoco.MjvCamera()
        self.option = mujoco.MjvOption()
        self.option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.overlay = SceneOverlay()
        self._renderer: mujoco.Renderer | None = None

    def render(self, trace: EpisodeTrace, *, beams: bool = False) -> np.ndarray:
        if self._renderer is None:
            _preload_llvm_users()
            self._renderer = mujoco.Renderer(self.env.model, self.size, self.size, max_geom=20000)
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.view == "chase"
        set_view(self.cam, self.env, self.view)
        self._renderer.update_scene(self.env.data, camera=self.cam, scene_option=self.option)
        draw_scene(self._renderer.scene, self.overlay, self.env, trace, beams=beams)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def info_lines(policy_name: str, trace: EpisodeTrace, *, repeat: int = 0, notes: Sequence[str] = ()) -> list[str]:
    """The episode details shown beside the scene (``repeat`` counts from 0, shown from 1;
    ``notes`` are added as they are)."""
    step = trace.step
    if step is None:
        return [policy_name]
    sc, priv = step.scenario, step.privileged
    goal = "goal hidden at start" if sc.los_blocked else "goal visible at start"
    lines = [policy_name, f"{sc.scenario_id}   {sc.num_goals} flag{'s' if sc.num_goals > 1 else ''}, {goal}",
             f"\"{step.instruction}\"" if step.instruction else "(no instruction)"]
    extra = list(notes)
    if repeat:
        extra.append(f"repeat {repeat + 1}")
    if extra:
        lines.append(", ".join(extra))
    lines.append(f"time {step.raw.t:5.1f} / {sc.time_limit:.0f} s    target {priv.distance_to_goal:4.1f} m away")
    cmd = trace.commands[-1] if trace.commands else np.zeros(2)
    vel = step.raw.velocity
    lines.append(f"command   v {cmd[0]:+.2f} m/s   w {cmd[1]:+.2f} rad/s")
    lines.append(f"measured  v {vel[0]:+.2f} m/s   w {vel[1]:+.2f} rad/s")
    if trace.plan is not None:
        ago = int(step.raw.step) - trace.plan[0]
        lines.append(f"predictions {trace.predictions}   last one {ago} step{'s' if ago != 1 else ''} ago")
    return lines


def command_plot(trace: EpisodeTrace, spec: ActionSpec, width: int, height: int) -> np.ndarray:
    """Past commands (blue) and the latest prediction ahead of now (orange), for v and w."""
    img = Image.new("RGB", (width, height), PANEL_BG)
    d = ImageDraw.Draw(img)
    font = _font(13)
    rows = (("v (m/s)", 0, spec.v_min, spec.v_max), ("w (rad/s)", 1, -spec.w_max, spec.w_max))
    row_h = height // 2
    future_s = HISTORY_S / 2
    span = HISTORY_S + future_s
    left, right = 70, width - 8
    now = trace.step.raw.t if trace.step is not None else 0.0

    def x_of(t: float) -> float:
        return left + (t - (now - HISTORY_S)) / span * (right - left)

    for label, k, lo, hi in rows:
        top, bottom = k * row_h + 8, (k + 1) * row_h - 8

        def y_of(v: float) -> float:
            return bottom - (float(np.clip(v, lo, hi)) - lo) / (hi - lo) * (bottom - top)

        d.rectangle([left, top, right, bottom], outline=(60, 64, 72))
        if lo < 0 < hi:
            d.line([left, y_of(0.0), right, y_of(0.0)], fill=(70, 74, 82))
        d.text((6, top), label, fill=MUTED, font=font)
        d.text((6, bottom - 14), f"{lo:+.1f}", fill=MUTED, font=font)
        d.text((6, top + 14), f"{hi:+.1f}", fill=MUTED, font=font)
        pts = [(x_of(t), y_of(c[k])) for t, c in zip(trace.times, trace.commands) if t >= now - HISTORY_S]
        if len(pts) > 1:
            d.line(pts, fill=PATH_RGB, width=2)
        parts = trace.split_plan()
        if parts is not None and trace.step is not None:
            start, chunk, _ = trace.plan
            n_exec = len(chunk) if trace.executed is None else max(1, min(int(trace.executed), len(chunk)))
            t0 = now - (int(trace.step.raw.step) - start) * trace.dt
            for a, b, colour in ((n_exec - 1, len(chunk), PLAN_REST_RGB), (0, n_exec, PLAN_RGB)):
                seg = [(x_of(t0 + i * trace.dt), y_of(chunk[i, k])) for i in range(a, b)]
                if len(seg) > 1:
                    d.line(seg, fill=colour, width=2)
        d.line([x_of(now), top, x_of(now), bottom], fill=(200, 200, 200))
    return np.asarray(img)


def _resize(img: np.ndarray, width: int) -> Image.Image:
    h, w = img.shape[:2]
    return Image.fromarray(img).resize((width, max(1, round(h * width / w))), Image.BILINEAR)


def compose_frame(scene: np.ndarray, camera: np.ndarray | None, lines: list[str], plot: np.ndarray,
                  banner: str = "", panel_width: int = 400) -> np.ndarray:
    """One video frame: the scene on the left; camera, details and command plot on the right."""
    h = scene.shape[0]
    frame = Image.new("RGB", (scene.shape[1] + panel_width, h), PANEL_BG)
    canvas = Image.fromarray(scene)
    d = ImageDraw.Draw(canvas)
    small = _font(15)
    legend = [("driven path", PATH_RGB), ("prediction (executed part)", PLAN_RGB),
              ("rest of the prediction", PLAN_REST_RGB), ("target", (255, 255, 255))]
    y = h - 22 * len(legend) - 8
    d.rectangle([6, y - 6, 250, h - 6], fill=(0, 0, 0))
    for text, colour in legend:
        d.line([14, y + 9, 40, y + 9], fill=colour, width=4)
        d.text((48, y + 1), text, fill=TEXT, font=small)
        y += 22
    if banner:
        word, colour = BANNERS.get(banner, (banner.upper(), (90, 90, 90)))
        big = _font(44)
        box = d.textbbox((0, 0), word, font=big)
        bw, bh = box[2] - box[0], box[3] - box[1]
        x0, y0 = (scene.shape[1] - bw) // 2 - 24, 24
        d.rectangle([x0, y0, x0 + bw + 48, y0 + bh + 30], fill=colour)
        d.text((x0 + 24, y0 + 10), word, fill=(255, 255, 255), font=big)
    frame.paste(canvas, (0, 0))
    x, y = scene.shape[1], 0
    if camera is not None:
        cam = _resize(camera, panel_width)
        frame.paste(cam, (x, 0))
        ImageDraw.Draw(frame).text((x + 8, 6), "robot camera", fill=(255, 255, 255), font=small)
        y = cam.height
    d = ImageDraw.Draw(frame)
    font = _font(15)
    y += 10
    for i, line in enumerate(lines):
        d.text((x + 10, y), line, fill=TEXT if i else (255, 255, 255), font=_font(17) if i == 0 else font)
        y += 24 if i == 0 else 21
    plot_img = Image.fromarray(plot)
    frame.paste(plot_img, (x, h - plot_img.height))
    return np.asarray(frame)


class VideoWriter:
    """Writes RGB frames to an MP4 file (H.264 where available)."""

    CODECS = ("libx264", "libopenh264", "mpeg4")

    def __init__(self, path: str | Path, fps: float, width: int, height: int) -> None:
        import av

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), "w")
        rate = Fraction(fps).limit_denominator(1000)
        self.stream = None
        for codec in self.CODECS:
            try:
                stream = self.container.add_stream(codec, rate=rate)
            except Exception:  # noqa: BLE001 - this FFmpeg build lacks the encoder
                continue
            stream.width, stream.height, stream.pix_fmt = int(width), int(height), "yuv420p"
            if codec == "libx264":
                stream.options = {"crf": "20", "preset": "veryfast"}
            else:
                stream.bit_rate = 6_000_000
            self.stream = stream
            break
        if self.stream is None:
            self.container.close()
            raise RuntimeError("no MP4 video encoder available in this PyAV/FFmpeg build")

    def write(self, frame: np.ndarray) -> None:
        import av

        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
        for packet in self.stream.encode(vf):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


class _Jump(Exception):
    """Live viewer: leave the running episode and continue with episode ``target``."""

    def __init__(self, target: int) -> None:
        super().__init__(target)
        self.target = target


@dataclass
class _LiveState:
    paused: bool = False
    step_once: bool = False
    speed: float = 1.0


class PolicyVisualizer:
    """Runs episodes of a loaded policy with the evaluator and shows them.

    ``loaded`` is a :class:`~magni_il.policies.loading.LoadedPolicy`. ``view`` is
    ``topdown`` (whole arena) or ``chase`` (following the robot); ``beams`` draws
    the LiDAR beams.
    """

    def __init__(self, evaluator: Evaluator, loaded: Any, *, view: str = "topdown", beams: bool = False,
                 size: int = 720) -> None:
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        self.evaluator, self.loaded, self.view, self.beams = evaluator, loaded, view, beams
        self.size = int(size)
        self.env = evaluator.env
        self.spec = ActionSpec.from_control(self.env.cfg.control)
        self.tap = PredictionTap(loaded.policy)
        self.trace = EpisodeTrace(self.env.control_dt, executed_per_prediction(loaded))
        self._scene: SceneCamera | None = None

    def _prepare(self, run: PlannedEpisode) -> None:
        """Put a policy that samples noise in the state it had at this episode of the run."""
        policy = self.loaded.policy
        if hasattr(policy, "reseed"):
            policy.reseed(run.repeat)
            for _ in range(run.position):
                policy.reset()
        self.tap.reset()

    def _run(self, run: PlannedEpisode, on_step: Callable[[EpisodeStep], None]) -> EpisodeResult:
        self._prepare(run)
        result = self.evaluator.run_episode(self.loaded.policy, run.scenario, instruction=run.instruction,
                                            on_step=on_step)
        result.repeat = run.repeat
        return result

    def _lines(self, run: PlannedEpisode) -> list[str]:
        return info_lines(self.loaded.description, self.trace, repeat=run.repeat)

    def video(self, run: PlannedEpisode, path: str | Path, *, every: int = 1, speed: float = 1.0,
              hold_s: float = 2.0) -> EpisodeResult:
        """Run one episode and write it to an MP4 file.

        ``every``: draw every n-th control step; ``speed``: playback speed
        (1 = real time); the last frame is held for ``hold_s`` seconds.
        """
        every = max(1, int(every))
        fps = self.env.control_hz * float(speed) / every
        if self._scene is None:
            self._scene = SceneCamera(self.env, self.size, self.view)
        panel = 400
        writer = VideoWriter(path, fps, self.size + panel, self.size)
        frames = {"n": 0}

        def draw(step: EpisodeStep) -> None:
            self.trace.update(step, self.tap)
            if not (step.done or step.event != "step" or step.raw.step % every == 0):
                return
            banner = self.trace.outcome_key
            frame = compose_frame(self._scene.render(self.trace, beams=self.beams), step.raw.image,
                                  self._lines(run), command_plot(self.trace, self.spec, panel, 190), banner, panel)
            for _ in range(max(1, round(hold_s * fps)) if step.done else 1):
                writer.write(frame)
                frames["n"] += 1

        try:
            return self._run(run, draw)
        finally:
            writer.close()

    def live(self, runs: list[PlannedEpisode], *, speed: float = 1.0,
             launcher: Callable[..., Any] | None = None, report: Callable[[EpisodeResult], None] | None = None
             ) -> list[EpisodeResult]:
        """Show ``runs`` one after another in the MuJoCo viewer (a desktop window).

        Keys: Space pause/continue, Right one step while paused, Enter next
        episode, Left previous episode, Backspace restart the episode, Up/Down
        faster/slower. Close the window to quit.
        """
        from ..utils.platform import ensure_viewer_supported

        if launcher is None:
            from mujoco import viewer as mujoco_viewer

            ensure_viewer_supported()
            launcher = mujoco_viewer.launch_passive
        keys: "queue.SimpleQueue[int]" = queue.SimpleQueue()
        state = _LiveState(speed=max(0.1, float(speed)))
        results: list[EpisodeResult] = []
        env = self.env

        def handle_keys(viewer: Any, index: int, episode_running: bool) -> None:
            while True:
                try:
                    code = keys.get_nowait()
                except queue.Empty:
                    return
                if code == Key.SPACE:
                    state.paused = not state.paused
                elif code == Key.RIGHT:
                    state.step_once = True
                elif code == Key.ENTER:
                    raise _Jump(index + 1)
                elif code == Key.LEFT:
                    raise _Jump(max(0, index - 1))
                elif code == Key.BACKSPACE:
                    raise _Jump(index)
                elif code == Key.UP:
                    state.speed = min(8.0, state.speed * 2)
                elif code == Key.DOWN:
                    state.speed = max(0.125, state.speed / 2)
            if episode_running and env.external_reset_detected():  # the viewer's own reset
                raise _Jump(index)

        def show(viewer: Any, run: PlannedEpisode, index: int) -> None:
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                draw_scene(viewer.user_scn, self._live_overlay, env, self.trace, beams=self.beams)
            status = "PAUSED" if state.paused else f"speed x{state.speed:g}"
            key = self.trace.outcome_key
            banner = BANNERS.get(key, (key.upper(), None))[0]
            head = f"episode {index + 1}/{len(runs)}  ({run.group})   {status}" + (f"\n{banner}" if banner else "")
            hud = [(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, head, ""),
                   (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "\n".join(self._lines(run)), ""),
                   (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                    "Space\nRight\nEnter\nLeft\nBackspace\nUp / Down",
                    "pause / continue\none step (paused)\nnext episode\nprevious episode\nrestart episode\n"
                    "faster / slower")]
            viewer.set_texts(hud)
            images = []
            vp = viewer.viewport
            width = vp.width if vp is not None else 1280
            step = self.trace.step
            if step is not None and step.raw.has_image:
                cam = np.asarray(_resize(step.raw.image, 400))
                images.append((mujoco.MjrRect(width - 410, 210, cam.shape[1], cam.shape[0]), cam))
            plot = command_plot(self.trace, self.spec, 400, 190)
            images.append((mujoco.MjrRect(width - 410, 10, plot.shape[1], plot.shape[0]), plot))
            viewer.set_images(images)
            viewer.sync()

        self._live_overlay = SceneOverlay()
        with launcher(env.model, env.data, key_callback=lambda code: keys.put(int(code)),
                      show_left_ui=False, show_right_ui=False) as viewer:
            index = 0
            while viewer.is_running():
                if index >= len(runs):  # all shown: wait for Left / Backspace or the window to close
                    while viewer.is_running():
                        try:
                            handle_keys(viewer, len(runs) - 1, False)
                        except _Jump as jump:
                            if jump.target < len(runs):
                                index = jump.target
                                break
                        time.sleep(0.05)
                    continue
                run = runs[index]
                clock = {"next": time.perf_counter()}

                def on_step(step: EpisodeStep, run=run, index=index) -> None:
                    self.trace.update(step, self.tap)
                    if step.event == "start":
                        set_view(viewer.cam, env, self.view)
                    elif self.view == "chase":
                        set_view(viewer.cam, env, self.view)
                    show(viewer, run, index)
                    handle_keys(viewer, index, True)
                    while state.paused and not state.step_once and viewer.is_running():
                        time.sleep(0.03)
                        handle_keys(viewer, index, True)
                        show(viewer, run, index)
                    state.step_once = False
                    if not viewer.is_running():
                        raise _Jump(len(runs))
                    clock["next"] += env.control_dt / state.speed
                    delay = clock["next"] - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    elif delay < -0.25:
                        clock["next"] = time.perf_counter()

                try:
                    result = self._run(run, on_step)
                except _Jump as jump:
                    index = jump.target
                    continue
                results.append(result)
                if report is not None:
                    report(result)
                end = time.perf_counter() + 2.0 / state.speed  # show the outcome, then move on
                try:
                    while viewer.is_running() and (time.perf_counter() < end or state.paused):
                        handle_keys(viewer, index, False)
                        show(viewer, run, index)
                        time.sleep(0.03)
                except _Jump as jump:
                    index = jump.target
                    continue
                index += 1
        return results

    def close(self) -> None:
        self.tap.close()
        if self._scene is not None:
            self._scene.close()
            self._scene = None
