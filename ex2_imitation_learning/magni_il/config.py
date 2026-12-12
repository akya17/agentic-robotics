"""Typed configuration objects for the simulator, the teleoperation and the four tasks.

Every configuration is a (frozen) dataclass that can be created from / written
to YAML. Unknown keys raise :class:`ConfigError` so that typos in YAML files are
caught early instead of being silently ignored.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, TypeVar

import yaml

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised for malformed or inconsistent configuration files."""


# --------------------------------------------------------------------------- #
# Generic dataclass <-> dict helpers
# --------------------------------------------------------------------------- #
def _convert(value: Any, annotation: Any, where: str) -> Any:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping for {annotation.__name__}")
        return dataclass_from_dict(annotation, value, where)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(v, args[0], where) for v in value)
        if len(args) != len(value):
            raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
        return tuple(_convert(v, a, where) for v, a in zip(value, args))
    if origin in (dict, Mapping) or annotation is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping")
        vt = args[1] if len(args) == 2 else Any
        return {k: _convert(v, vt, f"{where}.{k}") for k, v in value.items()}
    if origin is typing.Union or str(origin) == "types.UnionType":
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        return _convert(value, non_none[0], where) if len(non_none) == 1 else value
    if annotation is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if annotation is int and isinstance(value, bool):
        raise ConfigError(f"{where}: expected int, got bool")
    return value


def dataclass_from_dict(cls: type[T], data: Mapping[str, Any], where: str = "") -> T:
    """Strictly build dataclass ``cls`` from ``data`` (unknown keys are errors)."""
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{where or cls.__name__}: unknown key(s) {sorted(unknown)}")
    kwargs = {k: _convert(v, hints[k], f"{where or cls.__name__}.{k}") for k, v in data.items()}
    return cls(**kwargs)


def to_plain(obj: Any) -> Any:
    """Convert dataclasses/tuples/numpy scalars into YAML/JSON-friendly objects."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        return obj.item()
    return obj


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top-level YAML must be a mapping")
    return data


def stable_hash(obj: Any) -> str:
    """Short deterministic hash of a JSON-serialisable object (config fingerprint)."""
    payload = json.dumps(to_plain(obj), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Simulator configuration (configs/env.yaml + configs/sensors.yaml)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RobotConfig:
    """Geometric constants of the Magni base (must match ``magni.xml``)."""

    wheel_radius: float = 0.1
    track_width: float = 0.326
    effective_track_width: float = 0.366  # calibrated: caster scrub makes the base turn slower
    max_wheel_speed: float = 10.0  # rad/s, actuator ctrlrange in magni.xml
    footprint_radius: float = 0.40  # circumscribed radius around the wheel axle centre
    lidar_mount: tuple[float, float, float] = (0.0, 0.0, 0.21)  # in the base frame


@dataclass(frozen=True)
class ControlConfig:
    """Control rate, command limits and low-level acceleration limits."""

    control_hz: float = 20.0
    physics_hz: float = 500.0  # must match the timestep of magni.xml (0.002 s)
    v_min: float = -0.2
    v_max: float = 0.6
    w_max: float = 1.5
    accel_v: float = 1.0  # m/s^2 (low-level ramp, emulates the motor controller)
    accel_w: float = 4.0  # rad/s^2


@dataclass(frozen=True)
class LidarSensorConfig:
    """Planar LiDAR.  ``num_beams``, ``fov_deg`` and ``max_range`` are set in sensors.yaml."""

    num_beams: int = 360
    fov_deg: float = 360.0  # centred on the heading
    max_range: float = 4.0
    min_range: float = 0.05
    noise_std: float = 0.005  # m, Gaussian, deterministic per episode


@dataclass(frozen=True)
class CameraSensorConfig:
    """Front RGB camera.  ``width``, ``height`` and ``fovy_deg`` are set in sensors.yaml."""

    mount: tuple[float, float, float] = (0.12, 0.0, 0.30)  # base frame (m)
    pitch_deg: float = 10.0  # downward tilt
    fovy_deg: float = 90.0  # vertical field of view
    width: int = 320
    height: int = 240


# keys of configs/sensors.yaml - everything else of the sensors is fixed by env.yaml
SENSOR_OVERRIDE_KEYS: dict[str, tuple[str, ...]] = {
    "lidar": ("num_beams", "fov_deg", "max_range"),
    "camera": ("width", "height", "fovy_deg"),
}
MAX_CAMERA_SIZE = (1280, 960)  # off-screen buffer of the compiled model (width, height)


@dataclass(frozen=True)
class GoalMarkerConfig:
    """Visual goal markers: a disc on the floor, a pole and a coloured flag."""

    colors: dict[str, tuple[float, float, float]] = field(default_factory=lambda: {
        "red": (0.90, 0.10, 0.10), "green": (0.10, 0.80, 0.20),
        "blue": (0.10, 0.30, 0.95), "yellow": (0.95, 0.85, 0.10)})
    flag_height: float = 0.70  # m, centre of the flag above the floor
    flag_radius: float = 0.12
    pole_radius: float = 0.02


@dataclass(frozen=True)
class EpisodeConfig:
    goal_tolerance: float = 0.30
    terminate_on_collision: bool = True
    time_limit_base: float = 15.0  # s (the goal may have to be found first)
    time_limit_factor: float = 3.0  # x (geodesic distance / v_max)


@dataclass(frozen=True)
class ScenarioDistribution:
    """Parameters of the procedural layout generator."""

    arena_size: tuple[float, float] = (5.0, 7.0)  # side length range (m), sampled per axis
    num_obstacles: tuple[int, int] = (4, 7)
    kind_weights: dict[str, float] = field(
        default_factory=lambda: {"box": 0.55, "cylinder": 0.45, "wall": 0.0}
    )
    box_half_size: tuple[float, float] = (0.15, 0.45)
    cylinder_radius: tuple[float, float] = (0.15, 0.35)
    wall_length: tuple[float, float] = (1.0, 2.0)
    wall_thickness: tuple[float, float] = (0.08, 0.15)
    obstacle_height: tuple[float, float] = (0.5, 1.0)
    num_goals: tuple[int, int] = (1, 1)  # goal candidates per layout (one of them is the target)
    goal_separation: float = 1.5  # m, minimum distance between two goal candidates
    start_goal_distance: tuple[float, float] = (2.5, 5.0)  # start -> target (straight line)
    start_clearance: float = 0.65
    goal_clearance: float = 0.55
    inflation: float = 0.45  # free-space clearance required for feasibility
    blocked_line_of_sight_prob: float = 0.6
    goal_visible_distance: float = 1.5  # target in line of sight >= this far (path length) before arrival
    grid_resolution: float = 0.1
    max_attempts: int = 200


@dataclass(frozen=True)
class SplitSpec:
    """A named, seed-disjoint stream of scenarios drawn from one distribution."""

    distribution: str
    split_id: int
    description: str = ""
    recordable: bool = False  # True for the splits on which demonstrations may be recorded


# the same task under an earlier way of computing the fingerprint (datasets recorded before stay valid)
_TASK_FINGERPRINT_ALIASES: dict[str, str] = {"4b63528a7f56": "0bad10bdd7a4"}


@dataclass(frozen=True)
class EnvConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    lidar: LidarSensorConfig = field(default_factory=LidarSensorConfig)
    camera: CameraSensorConfig = field(default_factory=CameraSensorConfig)
    goals: GoalMarkerConfig = field(default_factory=GoalMarkerConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    distributions: dict[str, ScenarioDistribution] = field(
        default_factory=lambda: {"train": ScenarioDistribution()}
    )
    splits: dict[str, SplitSpec] = field(
        default_factory=lambda: {"train": SplitSpec("train", 0, recordable=True)}
    )
    base_entropy: int = 20261108
    max_boxes: int = 24
    max_cylinders: int = 16
    max_goals: int = 4

    # ----------------------------------------------------------------- I/O
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnvConfig":
        cfg = dataclass_from_dict(cls, data)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path | None = None,
                  sensors: str | Path | None | bool = None) -> "EnvConfig":
        """Load ``env.yaml`` and apply the sensor settings of ``sensors.yaml``.

        ``sensors=None`` uses ``configs/sensors.yaml`` if it exists, ``False``
        ignores it, a path selects another file.
        """
        from .paths import DEFAULT_ENV_CONFIG, DEFAULT_SENSOR_CONFIG

        data = load_yaml(path or DEFAULT_ENV_CONFIG)
        if sensors is not False:
            sp = Path(sensors) if sensors else DEFAULT_SENSOR_CONFIG
            if sensors or sp.is_file():
                data = apply_sensor_overrides(data, load_yaml(sp), where=str(sp))
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

    def fingerprint(self) -> str:
        return stable_hash(self.to_dict())

    def task_fingerprint(self) -> str:
        """Hash of the task as it is recorded: everything except the student-configurable
        sensor settings, restricted to the recordable splits and their distributions."""
        d = self.to_dict()
        for section, keys in SENSOR_OVERRIDE_KEYS.items():
            for k in keys:
                d[section].pop(k, None)
        rec = {n: s for n, s in d["splits"].items() if s["recordable"]}
        d["splits"] = rec
        d["distributions"] = {n: v for n, v in d["distributions"].items()
                              if any(s["distribution"] == n for s in rec.values())}
        h = stable_hash(d)
        return _TASK_FINGERPRINT_ALIASES.get(h, h)

    def sensor_settings(self) -> dict[str, dict[str, Any]]:
        """The student-configurable sensor values (what sensors.yaml may set)."""
        d = self.to_dict()
        return {s: {k: d[s][k] for k in keys} for s, keys in SENSOR_OVERRIDE_KEYS.items()}

    @property
    def recordable_splits(self) -> list[str]:
        return [name for name, s in self.splits.items() if s.recordable]

    # checks
    @property
    def control_dt(self) -> float:
        return 1.0 / self.control.control_hz

    def validate(self) -> None:
        ids = [s.split_id for s in self.splits.values()]
        if len(ids) != len(set(ids)):
            raise ConfigError("split_id values must be unique (seed streams must be disjoint)")
        for name, spec in self.splits.items():
            if spec.distribution not in self.distributions:
                raise ConfigError(f"split '{name}' uses unknown distribution '{spec.distribution}'")
        li = self.lidar
        if not (8 <= li.num_beams <= 2048):
            raise ConfigError("lidar.num_beams must be in [8, 2048]")
        if not (0.0 < li.fov_deg <= 360.0):
            raise ConfigError("lidar.fov_deg must be in (0, 360]")
        if not (li.min_range < li.max_range <= 12.0):
            raise ConfigError("lidar ranges must satisfy min_range < max_range <= 12 m")
        cam = self.camera
        if not (16 <= cam.width <= MAX_CAMERA_SIZE[0] and 16 <= cam.height <= MAX_CAMERA_SIZE[1]):
            raise ConfigError(f"camera width/height must be in [16, {MAX_CAMERA_SIZE[0]}] x "
                              f"[16, {MAX_CAMERA_SIZE[1]}]")
        if not (20.0 <= cam.fovy_deg <= 150.0):
            raise ConfigError("camera.fovy_deg must be in [20, 150]")
        c = self.control
        if not (c.v_min <= 0.0 < c.v_max and c.w_max > 0):
            raise ConfigError("control limits must satisfy v_min <= 0 < v_max and w_max > 0")
        ratio = c.physics_hz / c.control_hz
        if abs(ratio - round(ratio)) > 1e-9:
            raise ConfigError("physics_hz must be an integer multiple of control_hz")
        r = self.robot
        if r.effective_track_width < r.track_width:
            raise ConfigError("effective_track_width must be >= track_width")
        if c.v_max > r.max_wheel_speed * r.wheel_radius:
            raise ConfigError("v_max exceeds what the wheels can deliver")
        if len(self.goals.colors) < self.max_goals:
            raise ConfigError("goals.colors needs at least max_goals distinct colours")
        for name, dist in self.distributions.items():
            lo, hi = dist.num_goals
            if not (1 <= lo <= hi <= self.max_goals):
                raise ConfigError(f"distribution '{name}': num_goals must be within [1, max_goals]")


def apply_sensor_overrides(env: Mapping[str, Any], sensors: Mapping[str, Any],
                           where: str = "sensors.yaml") -> dict[str, Any]:
    """Merge the student-configurable sensor values into an env.yaml dictionary."""
    out = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in env.items()}
    unknown = set(sensors) - set(SENSOR_OVERRIDE_KEYS)
    if unknown:
        raise ConfigError(f"{where}: unknown section(s) {sorted(unknown)}; allowed: "
                          f"{sorted(SENSOR_OVERRIDE_KEYS)}")
    for section, values in sensors.items():
        if values is None:
            continue
        if not isinstance(values, Mapping):
            raise ConfigError(f"{where}.{section}: expected a mapping")
        bad = set(values) - set(SENSOR_OVERRIDE_KEYS[section])
        if bad:
            raise ConfigError(f"{where}.{section}: {sorted(bad)} cannot be changed here; "
                              f"allowed: {list(SENSOR_OVERRIDE_KEYS[section])}")
        out.setdefault(section, {})
        out[section].update(values)
    return out


# --------------------------------------------------------------------------- #
# Language instructions (configs/instructions.yaml, fixed)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class InstructionConfig:
    """Instruction templates; ``{color}`` is replaced by the target's colour name."""

    seen: tuple[str, ...] = ("drive to the {color} flag", "go to the {color} flag",
                             "navigate to the {color} flag")

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "InstructionConfig":
        from .paths import DEFAULT_INSTRUCTIONS

        cfg = dataclass_from_dict(cls, load_yaml(path or DEFAULT_INSTRUCTIONS).get("instructions", {}))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.seen:
            raise ConfigError("instructions.seen must not be empty")
        for t in self.seen:
            if t.count("{color}") != 1:
                raise ConfigError(f"instruction template {t!r} must contain '{{color}}' exactly once")

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


# --------------------------------------------------------------------------- #
# Student-owned settings (configs/teleop.yaml, configs/dataset.yaml)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TeleopConfig:
    """Keyboard teleoperation and recording settings (Task 1)."""

    v_step: float = 0.1  # m/s per key press
    w_step: float = 0.3  # rad/s per key press
    v_limit: float | None = None  # optional tighter limits than the robot's (None = robot limits)
    w_limit: float | None = None
    use_videos: bool = True  # store camera frames as MP4 (True) or PNG images (False)
    save_failures: bool = False  # keep episodes that end in a collision or timeout
    min_frames: int = 10  # shorter recordings are discarded
    trim_idle_start: bool = True  # drop idle frames before the first motion command

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "TeleopConfig":
        from .paths import DEFAULT_TELEOP_CONFIG

        return dataclass_from_dict(cls, load_yaml(path or DEFAULT_TELEOP_CONFIG).get("teleop", {}))

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = True
    image_shift: int = 4  # pixels, random translation (pad + crop)
    brightness: float = 0.2  # +/- relative
    contrast: float = 0.2
    saturation: float = 0.2
    lidar_noise_std: float = 0.01  # fraction of max_range
    lidar_dropout: float = 0.01  # probability that a beam reads max_range


@dataclass(frozen=True)
class DatasetConfig:
    """Preprocessing, splitting and loading settings (Task 2)."""

    image_size: tuple[int, int] = (96, 128)  # (height, width) fed to the policy
    image_normalization: str = "imagenet"  # imagenet | unit (only scale to [0, 1])
    lidar_beams: int | None = None  # downsample to this many beams (min-pooling), None = keep
    lidar_normalization: str = "linear"  # linear (r / max_range) | inverse (min_range / r)
    action_normalization: str = "bounds"  # bounds (to [-1, 1] by robot limits) | mean_std
    state_normalization: str = "bounds"  # bounds | mean_std
    chunk_size: int = 20  # actions per training sample (ACT); 1 = single-step
    val_fraction: float = 0.15  # fraction of *layouts* held out for validation
    split_seed: int = 0
    batch_size: int = 32
    num_workers: int = 0
    outcomes: tuple[str, ...] = ("success",)  # episodes used for training
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "DatasetConfig":
        from .paths import DEFAULT_DATASET_CONFIG

        cfg = dataclass_from_dict(cls, load_yaml(path or DEFAULT_DATASET_CONFIG).get("dataset", {}))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.image_normalization not in ("imagenet", "unit"):
            raise ConfigError("dataset.image_normalization must be 'imagenet' or 'unit'")
        if self.lidar_normalization not in ("linear", "inverse"):
            raise ConfigError("dataset.lidar_normalization must be 'linear' or 'inverse'")
        for key in ("action_normalization", "state_normalization"):
            if getattr(self, key) not in ("bounds", "mean_std"):
                raise ConfigError(f"dataset.{key} must be 'bounds' or 'mean_std'")
        h, w = self.image_size
        if not (16 <= h <= 960 and 16 <= w <= 1280):
            raise ConfigError("dataset.image_size out of range")
        if self.chunk_size < 1:
            raise ConfigError("dataset.chunk_size must be >= 1")
        if not (0.0 <= self.val_fraction < 1.0):
            raise ConfigError("dataset.val_fraction must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


# --------------------------------------------------------------------------- #
# Task 3 - ACT
# --------------------------------------------------------------------------- #
EXECUTION_MODES = ("open_loop", "receding", "temporal_ensemble")


@dataclass(frozen=True)
class ACTModelConfig:
    """Architecture of the Action Chunking Transformer (``configs/act.yaml``, section ``model``)."""

    backbone: dict[str, Any] = field(default_factory=dict)  # settings of your image backbone (layers.py)
    lidar_channels: tuple[int, ...] = (32, 64, 128)  # stride-2 Conv1d layers of the LiDAR encoder
    d_model: int = 256
    nhead: int = 8
    enc_layers: int = 4
    dec_layers: int = 1
    cvae_layers: int = 4
    ff_dim: int = 1024
    latent_dim: int = 32
    dropout: float = 0.1

    def validate(self) -> None:
        if not isinstance(self.backbone, Mapping):
            raise ConfigError("act.model.backbone must be a mapping (your backbone settings)")
        if self.d_model % self.nhead:
            raise ConfigError("act.model.d_model must be divisible by act.model.nhead")
        if min(self.enc_layers, self.dec_layers, self.cvae_layers, self.latent_dim, self.ff_dim) < 1:
            raise ConfigError("act.model: layer counts, latent_dim and ff_dim must be >= 1")
        if not self.lidar_channels:
            raise ConfigError("act.model.lidar_channels must not be empty")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError("act.model.dropout must be in [0, 1)")

    @staticmethod
    def upgrade(d: Mapping[str, Any]) -> dict[str, Any]:
        """A model configuration stored by an earlier project version, in the current layout:
        settings that are no longer fields of this class move into ``backbone``."""
        d = dict(d)
        backbone = d.get("backbone", {})
        backbone = dict(backbone) if isinstance(backbone, Mapping) else {"name": backbone}
        names = {f.name for f in dataclasses.fields(ACTModelConfig)}
        for key in [k for k in d if k not in names]:
            backbone[key] = d.pop(key)
        d["backbone"] = backbone
        return d


@dataclass(frozen=True)
class ACTTrainConfig:
    """Optimisation, validation and checkpointing (``configs/act.yaml``, section ``train``)."""

    steps: int = 20000  # optimiser steps
    lr: float = 1e-4  # transformer, encoders, heads
    lr_backbone: float = 1e-4  # image backbone (yours, layers.py)
    weight_decay: float = 1e-4
    warmup_steps: int = 500  # linear learning-rate warm-up
    grad_clip: float = 10.0  # max gradient norm
    kl_weight: float = 10.0  # beta of the CVAE objective
    episode_splits: tuple[str, ...] = ("train",)  # recording splits trained on (ACT ignores language)
    log_every: int = 100
    val_every: int = 1000  # offline validation (L1 with z = 0)
    val_batches: int | None = None  # limit the validation batches (None = all)
    closed_loop_every: int = 5000  # closed-loop validation on held-out layouts (0 = off)
    closed_loop_episodes: int = 10
    checkpoint_every: int = 5000
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda | mps

    def validate(self) -> None:
        if self.steps < 1 or self.log_every < 1 or self.val_every < 1 or self.checkpoint_every < 1:
            raise ConfigError("act.train: steps, log_every, val_every and checkpoint_every must be >= 1")
        if self.lr <= 0 or self.lr_backbone < 0 or self.weight_decay < 0 or self.kl_weight < 0:
            raise ConfigError("act.train: learning rates, weight_decay and kl_weight must be positive")
        if self.closed_loop_every < 0 or self.closed_loop_episodes < 0 or self.warmup_steps < 0:
            raise ConfigError("act.train: closed_loop_* and warmup_steps must be >= 0")
        if not self.episode_splits:
            raise ConfigError("act.train.episode_splits must not be empty")


@dataclass(frozen=True)
class ExecutionConfig:
    """How predicted action chunks are executed (``configs/act.yaml``, section ``execution``)."""

    mode: str = "temporal_ensemble"  # open_loop | receding | temporal_ensemble
    n_exec: int = 10  # receding: actions executed before the next prediction
    m: float = 0.01  # temporal_ensemble: weight exp(-m * i), i = 0 for the OLDEST prediction

    def validate(self) -> None:
        if self.mode not in EXECUTION_MODES:
            raise ConfigError(f"act.execution.mode must be one of {EXECUTION_MODES}")
        if self.n_exec < 1 or self.m < 0:
            raise ConfigError("act.execution: n_exec must be >= 1 and m >= 0")


@dataclass(frozen=True)
class ACTConfig:
    model: ACTModelConfig = field(default_factory=ACTModelConfig)
    train: ACTTrainConfig = field(default_factory=ACTTrainConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ACTConfig":
        from .paths import DEFAULT_ACT_CONFIG

        cfg = dataclass_from_dict(cls, load_yaml(path or DEFAULT_ACT_CONFIG).get("act", {}), "act")
        cfg.validate()
        return cfg

    def validate(self) -> None:
        self.model.validate()
        self.train.validate()
        self.execution.validate()

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


# --------------------------------------------------------------------------- #
# Task 4 - SmolVLA
# --------------------------------------------------------------------------- #
VLA_VARIANTS = ("A", "B", "C")
SMOLVLA_MAX_STATE_DIM = 32  # smolvla_base pads the state to 32 values and cannot take more


@dataclass(frozen=True)
class VLAInputsConfig:
    """What SmolVLA sees (``configs/vla.yaml``, section ``inputs``).

    ``A``: camera only; ``B``: camera + a LiDAR image (a second camera);
    ``C``: camera + LiDAR values in the state, after ``[v, w]``.
    """

    variant: str = "C"
    lidar_state_size: int = 30  # C: number of LiDAR values in the state
    lidar_image_size: int = 256  # B: side of the square LiDAR image (pixels)

    @property
    def uses_lidar_image(self) -> bool:
        return self.variant == "B"

    @property
    def uses_lidar_state(self) -> bool:
        return self.variant == "C"

    @property
    def state_dim(self) -> int:
        return 2 + (self.lidar_state_size if self.uses_lidar_state else 0)

    def validate(self) -> None:
        if self.variant not in VLA_VARIANTS:
            raise ConfigError(f"vla.inputs.variant must be one of {VLA_VARIANTS}")
        if not 1 <= self.lidar_state_size <= SMOLVLA_MAX_STATE_DIM - 2:
            raise ConfigError(f"vla.inputs.lidar_state_size must be in [1, {SMOLVLA_MAX_STATE_DIM - 2}]: SmolVLA "
                              f"accepts at most {SMOLVLA_MAX_STATE_DIM} state values, 2 are [v, w]")
        if not 32 <= self.lidar_image_size <= 1024:
            raise ConfigError("vla.inputs.lidar_image_size must be in [32, 1024]")

    @staticmethod
    def upgrade(d: Mapping[str, Any]) -> dict[str, Any]:
        """``d`` with the key names of earlier project versions renamed (``lidar_sectors``)."""
        d = dict(d)
        if "lidar_sectors" in d:
            d.setdefault("lidar_state_size", d.pop("lidar_sectors"))
            d.pop("lidar_sectors", None)
        return d


@dataclass(frozen=True)
class VLATrainConfig:
    """Fine-tuning with ``lerobot-train`` (``configs/vla.yaml``, section ``train``)."""

    base_model: str = "lerobot/smolvla_base"
    steps: int = 20000
    batch_size: int = 32
    n_action_steps: int = 10  # actions executed per prediction (0.5 s at 20 Hz)
    save_freq: int = 5000
    log_freq: int = 100
    num_workers: int = 0
    seed: int = 1000
    device: str = "cuda"  # cuda | mps | cpu (cpu only for smoke tests)
    episode_splits: tuple[str, ...] = ("train", "train_multi")  # recording splits trained on
    extra_args: tuple[str, ...] = ()  # further lerobot-train arguments, e.g. "--policy.optimizer_lr=5e-5"

    def validate(self) -> None:
        if min(self.steps, self.batch_size, self.n_action_steps, self.save_freq, self.log_freq) < 1:
            raise ConfigError("vla.train: steps, batch_size, n_action_steps, save_freq, log_freq must be >= 1")
        if self.num_workers < 0:
            raise ConfigError("vla.train.num_workers must be >= 0")
        if not self.episode_splits:
            raise ConfigError("vla.train.episode_splits must not be empty")


@dataclass(frozen=True)
class VLAConfig:
    inputs: VLAInputsConfig = field(default_factory=VLAInputsConfig)
    train: VLATrainConfig = field(default_factory=VLATrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "VLAConfig":
        from .paths import DEFAULT_VLA_CONFIG

        body = dict(load_yaml(path or DEFAULT_VLA_CONFIG).get("vla", {}))
        if "inputs" in body:
            body["inputs"] = VLAInputsConfig.upgrade(body["inputs"] or {})
        cfg = dataclass_from_dict(cls, body, "vla")
        cfg.validate()
        return cfg

    def validate(self) -> None:
        self.inputs.validate()
        self.train.validate()

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)
