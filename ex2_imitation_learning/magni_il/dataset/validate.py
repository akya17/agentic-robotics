"""Task 2 - inspection and validation of a recorded dataset.

Run it after every recording session (``python scripts/validate_dataset.py``):
broken or inconsistent episodes are much cheaper to find here than as a
mysteriously bad policy later.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..actions import ActionSpec
from ..config import EnvConfig
from ..data.schema import (ACTION_KEY, FEATURE_KEYS, FORBIDDEN_FEATURE_WORDS, IMAGE_KEY, LEROBOT_DEFAULT_KEYS,
                           LIDAR_KEY, OUTCOMES, STATE_KEY)
from ..paths import DEFAULT_REPO_ID
from .episodes import EpisodeTableError, load_episode_table, open_dataset

import pyarrow as pa
import pyarrow.parquet as pq

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    """One finding (provided)."""

    severity: str   # ERROR or WARNING
    check: str      # name of the check, see validate_dataset
    message: str
    episode: int | None = None  # episode index, None for dataset-wide findings


@dataclass
class ValidationReport:
    """All findings of :func:`validate_dataset` (provided)."""

    num_episodes: int = 0
    num_frames: int = 0
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == WARNING]

    @property
    def ok(self) -> bool:
        """True if there is no error (warnings are allowed)."""
        return not self.errors

    def bad_episodes(self) -> list[int]:
        """Sorted indices of episodes with at least one error."""
        return sorted({i.episode for i in self.errors if i.episode is not None})

    def add(self, severity: str, check: str, message: str, episode: int | None = None) -> None:
        self.issues.append(Issue(severity, check, message, episode))

    def summary(self) -> str:
        lines = [f"{self.num_episodes} episodes, {self.num_frames} frames: "
                 f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        for i in self.issues:
            where = f"episode {i.episode}" if i.episode is not None else "dataset"
            lines.append(f"  [{i.severity.upper():7s}] {i.check:<10s} {where}: {i.message}")
        return "\n".join(lines)


class GoalLeakError(ValueError):
    """An observation feature carries (or is named like) goal information."""


def assert_no_goal_information(feature_names: list[str] | tuple[str, ...]) -> None:
    """Raise :class:`GoalLeakError` if any observation feature may carry goal information.

    Every name that starts with ``"observation"`` is checked: if it contains one
    of ``FORBIDDEN_FEATURE_WORDS`` (case-insensitive) it is rejected.  The error
    message lists all offending names.  Other names (``action``, LeRobot's
    bookkeeping columns) are not checked.
    """
    # TODO(student): reject observation features named like goal information
    bad = []
    for name in feature_names:
        if not name.startswith("observation"):
            continue
        lower = name.lower()
        if any(word in lower for word in FORBIDDEN_FEATURE_WORDS):
            bad.append(name)
    if bad:
        raise GoalLeakError(f"observation features may carry goal information: {bad}")


MIN_EPISODE_FRAMES = 20


def _check_metadata(report: ValidationReport, table, env_cfg: EnvConfig) -> None:
    first = table[0]
    first_sensors = first.meta.get("sensors")
    fingerprint = env_cfg.task_fingerprint()

    for e in table:
        i = e.episode_index
        spec = env_cfg.splits.get(e.split)
        if spec is None or not spec.recordable:
            report.add(ERROR, "split", f"recorded on non-recordable split {e.split!r}", i)
        if e.outcome not in OUTCOMES:
            report.add(ERROR, "outcome", f"unknown outcome {e.outcome!r}", i)
        if e.meta.get("sensors") != first_sensors:
            report.add(ERROR, "sensors",
                       f"sensor settings {e.meta.get('sensors')} differ from episode "
                       f"{first.episode_index} ({first_sensors})", i)
        if e.meta.get("env_task_fingerprint") != fingerprint:
            report.add(WARNING, "task", "recorded with a different task setup than the current env.yaml", i)
        if e.length < MIN_EPISODE_FRAMES:
            report.add(WARNING, "length", f"only {e.length} frames", i)

    current = env_cfg.sensor_settings()
    if first_sensors != current:
        report.add(WARNING, "sensors",
                   f"dataset sensors {first_sensors} differ from the current configuration {current}")

def _check_layout(report: ValidationReport, features: dict) -> None:
    keys = {k for k in features if k not in LEROBOT_DEFAULT_KEYS}
    missing = sorted(set(FEATURE_KEYS) - keys)
    extra = sorted(keys - set(FEATURE_KEYS))
    if missing:
        report.add(ERROR, "layout", f"missing features: {missing}")
    if extra:
        report.add(ERROR, "layout", f"unexpected features: {extra}")

    img = features.get(IMAGE_KEY)
    if img is not None:
        shape = tuple(img["shape"])
        if img["dtype"] not in ("image", "video") or len(shape) != 3 or shape[2] != 3:
            report.add(ERROR, "layout", f"{IMAGE_KEY}: expected image/video (H, W, 3), "
                                        f"got {img['dtype']} {shape}")

    for key, size in ((LIDAR_KEY, None), (STATE_KEY, 2), (ACTION_KEY, 2)):
        f = features.get(key)
        if f is None:
            continue
        shape = tuple(f["shape"])
        if f["dtype"] != "float32" or len(shape) != 1 or (size is not None and shape[0] != size):
            want = f"(N,)" if size is None else f"({size},)"
            report.add(ERROR, "layout", f"{key}: expected float32 {want}, got {f['dtype']} {shape}")


def _check_sensor_match(report: ValidationReport, table, features: dict) -> None:
    """Passen die echten Shapes zu den Sensoreinstellungen, die im Sidecar stehen?"""
    try:
        claimed = table[0].meta["sensors"]
        n_beams = claimed["lidar"]["num_beams"]
        h, w = claimed["camera"]["height"], claimed["camera"]["width"]
    except (KeyError, TypeError):
        report.add(ERROR, "sensors", "sidecar has no complete sensor settings")
        return
    if LIDAR_KEY in features and tuple(features[LIDAR_KEY]["shape"]) != (n_beams,):
        report.add(ERROR, "sensors", f"LiDAR has shape {tuple(features[LIDAR_KEY]['shape'])}, "
                                     f"sensors claim {n_beams} beams")
    if IMAGE_KEY in features and tuple(features[IMAGE_KEY]["shape"])[:2] != (h, w):
        report.add(ERROR, "sensors", f"image has shape {tuple(features[IMAGE_KEY]['shape'])}, "
                                     f"sensors claim {h}x{w}")

def _column(tbl: pa.Table, name: str) -> np.ndarray:
    """Eine Parquet-Spalte als NumPy-Array; Listen-Spalten werden zu (rows, dim)."""
    col = tbl.column(name).combine_chunks()
    if pa.types.is_list(col.type) or pa.types.is_large_list(col.type) or pa.types.is_fixed_size_list(col.type):
        flat = col.flatten().to_numpy(zero_copy_only=False)
        return flat.reshape(len(col), -1)
    return col.to_numpy(zero_copy_only=False)


def _load_frame_columns(root: Path) -> dict[str, np.ndarray]:
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    names = ["index", "episode_index", "frame_index", "timestamp", LIDAR_KEY, ACTION_KEY]
    tbl = pa.concat_tables([pq.read_table(f, columns=names) for f in files])
    return {n: _column(tbl, n) for n in names}


def _check_frames(report: ValidationReport, table, frames: dict, env_cfg: EnvConfig) -> None:
    spec = ActionSpec.from_control(env_cfg.control)
    min_range = env_cfg.lidar.min_range
    ep_col = frames["episode_index"].reshape(-1)

    for e in table:
        i = e.episode_index
        sel = np.flatnonzero(ep_col == i)

        # timing
        if sel.size != e.length:
            report.add(ERROR, "timing", f"{sel.size} rows in the data, {e.length} expected", i)
            continue
        order = np.argsort(frames["frame_index"][sel].reshape(-1))
        sel = sel[order]
        fi = frames["frame_index"][sel].reshape(-1)
        if not np.array_equal(fi, np.arange(e.length)):
            report.add(ERROR, "timing", "frame_index is not 0, 1, 2, ... (missing or duplicated frames)", i)
        fps = float(e.meta.get("fps", env_cfg.control.control_hz))
        ts = frames["timestamp"][sel].reshape(-1)
        if not np.allclose(ts, fi / fps, atol=1e-3):
            report.add(ERROR, "timing", "timestamps do not match frame_index / fps", i)
        sim_time = np.asarray(e.meta.get("sim_time", []), dtype=np.float64)
        if sim_time.size != e.length or len(e.meta.get("pose", [])) != e.length:
            report.add(ERROR, "timing", "sim_time / pose in the sidecar do not have one entry per frame", i)
        elif e.length > 1 and not np.allclose(np.diff(sim_time), 1.0 / fps, atol=1e-6):
            report.add(ERROR, "timing", "simulated time does not advance by 1/fps per frame "
                                        "(skipped or duplicated control steps)", i)

        # LiDAR
        lidar = frames[LIDAR_KEY][sel]
        max_range = float(e.meta.get("sensors", {}).get("lidar", {}).get("max_range", env_cfg.lidar.max_range))
        if not np.all(np.isfinite(lidar)):
            report.add(ERROR, "lidar", "non-finite LiDAR readings", i)
        elif lidar.min() < min_range - 1e-4 or lidar.max() > max_range + 1e-4:
            report.add(ERROR, "lidar", f"readings in [{lidar.min():.3f}, {lidar.max():.3f}] m, "
                                       f"sensor range is [{min_range}, {max_range}] m", i)

        # actions
        act = frames[ACTION_KEY][sel].astype(np.float64)
        if act.ndim != 2 or act.shape[1] != 2 or not np.all(np.isfinite(act)):
            report.add(ERROR, "actions", "actions are not finite [v, w] pairs", i)
            continue
        if not spec.contains(act):
            report.add(ERROR, "actions", f"actions outside the limits: v in [{act[:, 0].min():.2f}, "
                                         f"{act[:, 0].max():.2f}], w in [{act[:, 1].min():.2f}, "
                                         f"{act[:, 1].max():.2f}]", i)
        idle = np.all(np.abs(act) < 1e-6, axis=1).mean()
        if idle > 0.5:
            report.add(WARNING, "actions", f"robot does nothing in {idle:.0%} of the frames", i)

def _check_images(report: ValidationReport, ds, table, features: dict) -> None:
    if IMAGE_KEY not in features:
        return
    h, w = tuple(features[IMAGE_KEY]["shape"])[:2]
    starts = np.cumsum([0] + [e.length for e in table])   # global index from first frames
    for e, start in zip(table, starts):
        for gidx in (int(start), int(start + e.length - 1)):   # first and last image
            try:
                img = np.asarray(ds[gidx][IMAGE_KEY], dtype=np.float32)
            except Exception as exc:
                report.add(ERROR, "images", f"cannot decode frame {gidx}: {exc}", e.episode_index)
                continue
            if img.shape not in ((3, h, w), (h, w, 3)):
                report.add(ERROR, "images", f"frame {gidx} has shape {img.shape}, expected {(h, w, 3)}",
                           e.episode_index)
            elif float(img.std()) < 1e-3:
                report.add(ERROR, "images", f"frame {gidx} is blank (rendering failed?)", e.episode_index)

def validate_dataset(root: str | Path, env_cfg: EnvConfig | None = None, *, repo_id: str = DEFAULT_REPO_ID,
                     check_images: bool = True) -> ValidationReport:
    """Check the dataset at ``root``; never raises for problems in the data, reports them instead.

    env_cfg defaults to the standard environment settings.

    The validator checks the dataset and reports problems as errors (E) or warnings (W):
      * Table (E): the episode list can't be read. The validator stops here, since nothing
        else can be checked reliably.
      * Data layout (E): the recorded fields are not the expected ones, or the camera,
        laser and robot-state data don't have the expected shape and type.
      * No goal information (E): the field names reveal the goal position, distance or
        direction. This is not allowed, because the policy must find the goal from what it sees.
      * Sensor settings (E): episodes were recorded with different sensor settings, or the
        data doesn't match the settings they claim. (W) The settings differ from the current
        configuration.
      * Task setup (W): an episode was recorded with a different task setup from the current one.
      * Split (E): an episode was recorded in a split that doesn't allow recording.
      * Outcome (E): an episode has an unknown outcome label.
      * Timing (E): frames are missing or duplicated, so the timestamps don't line up.
      * Laser readings (E): a reading is missing, invalid or outside the sensor's range.
      * Actions (E): an action is invalid or outside the robot's limits. (W) An episode where
        the robot does nothing for more than half its frames.
      * Length (W): an episode is very short.
      * Camera images (E, when image checks are on): the first or last image of an episode is
        the wrong size or is blank, which usually means rendering failed.

    Each problem for a single episode is reported with that episode's number. The report also
    gives the total number of episodes and frames.
    """
    # TODO(student): run all checks
    root = Path(root)
    env_cfg = env_cfg or EnvConfig.from_yaml()
    report = ValidationReport()

    # 1. Tabelle: ohne sie kann nichts weiter geprüft werden
    try:
        table = load_episode_table(root, repo_id)
    except Exception as exc:
        report.add(ERROR, "table", f"cannot build the episode table: {exc}")
        return report
    report.num_episodes = len(table)
    report.num_frames = sum(e.length for e in table)
    if not table:
        report.add(WARNING, "table", "dataset has no episodes")
        return report

    # 2.-6. Prüfungen nur auf Tabelle und Sidecar
    _check_metadata(report, table, env_cfg)

    # 7.-9. Schema
    try:
        ds = open_dataset(root, repo_id)
        features = dict(ds.features)
    except Exception as exc:
        report.add(ERROR, "layout", f"cannot open the dataset: {exc}")
        return report
    _check_layout(report, features)
    try:
        assert_no_goal_information(list(features))
    except GoalLeakError as exc:
        report.add(ERROR, "goal_leak", str(exc))
    _check_sensor_match(report, table, features)

    # 10.-12. echte Frame-Daten
    try:
        frames = _load_frame_columns(root)
    except Exception as exc:
        report.add(ERROR, "layout", f"cannot read the frame data: {exc}")
        return report
    _check_frames(report, table, frames, env_cfg)

    # 13. Kamerabilder
    if check_images:
        _check_images(report, ds, table, features)

    return report