"""Task 1 - demonstration recorder: episodes -> LeRobotDataset (v3) + sidecar.

See :mod:`magni_il.data.schema` for the on-disk layout. The recorder knows
nothing about keys or the viewer: the teleoperation session tells it when an
episode starts, hands it one frame per control step, and finally asks it to
save or discard the episode.
"""
from __future__ import annotations

import datetime as _dt
import platform
from pathlib import Path
from typing import Any, Sequence

from .. import __version__
from ..paths import DEFAULT_REPO_ID
from .schema import LEROBOT_DEFAULT_KEYS, OUTCOMES, ROBOT_TYPE, TASK_KEY, append_sidecar, read_sidecar
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def library_versions() -> dict[str, str]:
    """Versions stored with every episode (provided)."""
    import lerobot
    import mujoco

    return {"magni_il": __version__, "mujoco": mujoco.__version__, "lerobot": lerobot.__version__,
            "python": platform.python_version(), "platform": platform.platform(terse=True)}


class DatasetMismatchError(ValueError):
    """An existing dataset cannot be extended with the requested features / fps."""


class DemoRecorder:
    """Writes teleoperated episodes into a LeRobotDataset and a metadata sidecar.

    Parameters
    ----------
    root:
        Dataset directory. If ``root/meta/info.json`` exists, the dataset is
        **resumed** (``LeRobotDataset.resume``) and new episodes are appended;
        otherwise a new dataset is created there (``LeRobotDataset.create`` with
        ``robot_type=ROBOT_TYPE``).
    features:
        LeRobot feature specification (``magni_il.data.frames.dataset_features``).
    fps:
        Recording rate in frames per second (the control rate).
    repo_id, use_videos:
        Passed to LeRobot (``use_videos`` only matters when creating).
    session_meta:
        Extra metadata merged into every sidecar record (e.g. operator name).

    When resuming, the existing dataset must have the same ``fps`` and, ignoring
    LeRobot's default columns (``LEROBOT_DEFAULT_KEYS``), exactly the same feature
    keys with the same ``dtype`` and ``shape`` as ``features`` (image and video
    storage count as the same dtype); otherwise :class:`DatasetMismatchError` is
    raised with a message naming the difference - never append incompatible data.

    Episode protocol
    ----------------
    ``start_episode(meta)`` -> ``add_frame(frame, ...)`` x n -> ``save_episode(outcome)``
    or ``discard_episode()``.  ``start_episode`` while recording, and
    ``add_frame`` / ``save_episode`` while not recording, raise ``RuntimeError``.

    ``save_episode`` writes the buffered frames as one LeRobot episode and appends
    one sidecar record with every key of ``SIDECAR_REQUIRED_KEYS``
    (:mod:`magni_il.data.schema`): ``episode_index``, ``length``, ``outcome``,
    ``task`` (the task of the frames), ``sim_time`` and ``pose`` (one entry per
    frame, as passed to :meth:`add_frame`), ``fps``, ``recorded_at`` and
    ``versions`` (:func:`library_versions`) are filled in by the recorder; all
    other keys come from ``meta`` of :meth:`start_episode`, ``session_meta`` and
    ``extra`` (later sources win).  ``synthetic`` defaults to ``False``.
    """

    def __init__(self, root: str | Path, features: dict[str, dict[str, Any]], *, fps: int,
                 repo_id: str = DEFAULT_REPO_ID, use_videos: bool = True,
                 session_meta: dict[str, Any] | None = None) -> None:
        self.root = Path(root)
        self.features = features
        self.fps = int(fps)
        self.repo_id = repo_id
        self.session_meta = dict(session_meta or {})
        self._finalized = False
        # TODO(student): create or resume the LeRobotDataset (check compatibility when resuming)
        info_file = self.root / "meta" / "info.json"

        if info_file.is_file():
            self._ds = LeRobotDataset.resume(repo_id=self.repo_id, root=self.root)
            self._check_compatible()
        else:
            self._ds = LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=self.fps,
                features=self.features,
                root=self.root,
                robot_type=ROBOT_TYPE,
                use_videos=use_videos,
            )

        self._recording = False
        self._frames: list[float] = []
        self._sim_times: list[float] = []
        self._poses: list[list[float]] = []
        self._episode_meta: dict[str, Any] = {}
        self._task: str | None = None

    # you may add helper methods here
    def _check_compatible(self) -> None:
        """Raise DatasetMismatchError if the resumed dataset differs from what we want to record."""
        problems: list[str] = []

        # 1. fps
        if int(self._ds.fps) != self.fps:
            problems.append(f"fps: dataset has {self._ds.fps}, requested {self.fps}")

        # 2. Keys without LeRobots standard rows
        existing = {k: v for k, v in self._ds.features.items() if k not in LEROBOT_DEFAULT_KEYS}
        wanted = {k: v for k, v in self.features.items() if k not in LEROBOT_DEFAULT_KEYS}

        missing = sorted(set(wanted) - set(existing))
        extra = sorted(set(existing) - set(wanted))
        if missing:
            problems.append(f"features missing in dataset: {missing}")
        if extra:
            problems.append(f"features only in dataset: {extra}")

        # 3. dtype and shape for same keys
        def storage(dtype: str) -> str:
            return "visual" if dtype in ("image", "video") else dtype

        for key in sorted(set(wanted) & set(existing)):
            d_old, d_new = existing[key]["dtype"], wanted[key]["dtype"]
            if storage(d_old) != storage(d_new):
                problems.append(f"{key}: dtype {d_old!r} vs {d_new!r}")
            s_old, s_new = tuple(existing[key]["shape"]), tuple(wanted[key]["shape"])
            if s_old != s_new:
                problems.append(f"{key}: shape {s_old} vs {s_new}")

        if problems:
            raise DatasetMismatchError(f"cannot append to dataset at {self.root}: " + "; ".join(problems))

    def _reset_buffer(self) -> None:
        self._frames = []
        self._sim_times = []
        self._poses = []
        self._episode_meta = {}
        self._task = None
        self._recording = False
    # ------------------------------------------------------------ queries

    @property
    def is_recording(self) -> bool:
        # TODO(student): recording state
        return self._recording

    @property
    def num_frames(self) -> int:
        """Frames buffered in the current episode (0 when not recording)."""
        # TODO(student): buffered frame count
        return len(self._frames) if self._recording else 0

    @property
    def num_episodes(self) -> int:
        """Episodes in the dataset (saved in earlier sessions included)."""
        # TODO(student): episodes in the dataset
        return self._ds.num_episodes

    # ----------------------------------------------------------- protocol
    def start_episode(self, meta: dict[str, Any]) -> None:
        # TODO(student): begin buffering an episode
        if self._recording:
            raise RuntimeError("start_episode called while already recording")
        self._episode_meta = dict(meta)
        self._recording = True
        self._frames = []
        self._poses = []
        self._sim_times = []
        self._task = None

    def add_frame(self, frame: dict[str, Any], *, sim_time: float, pose: Sequence[float]) -> None:
        """Buffer one frame; ``sim_time`` (s) and ``pose`` ``[x, y, yaw]`` go to the sidecar only.

        All frames of an episode must carry the same task (``ValueError`` otherwise).
        ``frame`` itself is not modified (LeRobot's ``add_frame`` changes the dict it
        receives, so hand it a copy).
        """
        # TODO(student): buffer one frame
        if not self._recording:
            raise RuntimeError("add_frame called while not recording")

        task = frame[TASK_KEY]
        if self._task is None:
            self._task = task
        elif task != self._task:
            raise ValueError(f"task changed within episode: {self._task} -> {task}")

        self._frames.append(dict(frame))
        self._sim_times.append(float(sim_time))
        self._poses.append([float(p) for p in pose])

    def save_episode(self, outcome: str, extra: dict[str, Any] | None = None) -> int | None:
        """Write the buffered episode; returns its episode index, or ``None`` if it had no frames.

        ``outcome`` must be one of ``OUTCOMES`` (``ValueError`` otherwise; the episode
        then stays buffered and recording).  After a successful call the recorder is idle.
        """
        # TODO(student): save one episode and its sidecar record
        if not self._recording:
            raise RuntimeError(f"save_episode called while not recording")
        if outcome not in OUTCOMES:
            raise ValueError(f"{outcome} is not part of {OUTCOMES}")

        if not self._frames:
            self._reset_buffer()
            return None

        episode_index = self._ds.num_episodes

        for f in self._frames:
            self._ds.add_frame(dict(f))
        self._ds.save_episode()

        record: dict[str, Any] = {"synthetic": False}
        record.update(self._episode_meta)
        record.update(self.session_meta)
        record.update(extra or {})
        record.update({
            "episode_index": episode_index,
            "length": len(self._frames),
            "outcome": outcome,
            "task": self._task,
            "sim_time": list(self._sim_times),
            "pose": list(self._poses),
            "fps": self.fps,
            "recorded_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "versions": library_versions(),
        })
        append_sidecar(self.root, record)

        self._ds.finalize()
        self._ds = LeRobotDataset.resume(repo_id=self.repo_id, root=self.root)

        self._reset_buffer()
        return episode_index

    def discard_episode(self) -> int:
        """Drop the buffered frames; returns how many were dropped (0 if not recording)."""
        # TODO(student): drop the buffered episode
        if not self._recording:
            return 0
        else:
            n_dropped_frames = len(self._frames)
            self._reset_buffer()
            return n_dropped_frames

    def finalize(self) -> None:
        """Discard an unsaved episode and close the dataset files; safe to call twice."""
        # TODO(student): close the dataset exactly once
        if self._finalized:
            return
        self.discard_episode()
        self._ds.finalize()
        self._finalized = True

    def sidecar(self) -> list[dict[str, Any]]:
        """All sidecar records of the dataset (provided)."""
        return read_sidecar(self.root)
