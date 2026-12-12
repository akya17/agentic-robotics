"""Names and conventions of the Magni demonstration dataset (provided).

Demonstrations are stored as a **LeRobotDataset (v3)** plus one metadata
*sidecar* file::
    <root>/
      meta/info.json, meta/stats.json, meta/tasks.parquet, meta/episodes/...   (LeRobot)
      data/chunk-000/file-000.parquet                                            (LeRobot)
      videos/observation.images.front/chunk-000/file-000.mp4                     (LeRobot, if videos)
      meta/magni_episodes.jsonl                                                  (sidecar)

LeRobot features (one row per control step ``t``; the supervised pair is
``(observation[t], action[t])``, i.e. the action applied *after* observing):

=============================  ===============  ===========================================
key                            dtype / shape    meaning
=============================  ===============  ===========================================
``observation.images.front``   uint8 (H, W, 3)  front RGB camera (video or image storage)
``observation.lidar``          float32 (N,)     LiDAR ranges (m), beam angles: ``beam_angles``
``observation.state``          float32 (2,)     measured body velocity ``[v, w]``
``action``                     float32 (2,)     commanded body velocity ``[v, w]``
``task``                       str              language instruction of the episode
=============================  ===============  ===========================================

LeRobot adds ``timestamp`` (= frame_index / fps), ``frame_index``,
``episode_index``, ``index`` and ``task_index`` itself.

Sidecar ``meta/magni_episodes.jsonl``: one JSON object per saved episode, in
the order the episodes were saved.  Required keys are listed in
:data:`SIDECAR_REQUIRED_KEYS`; the simulated time and the (privileged) robot
pose of every frame are stored there for synchronisation checks and plots -
never as policy inputs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

IMAGE_KEY = "observation.images.front"
LIDAR_KEY = "observation.lidar"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
TASK_KEY = "task"
FEATURE_KEYS = (IMAGE_KEY, LIDAR_KEY, STATE_KEY, ACTION_KEY)
#: columns LeRobot adds to every dataset
LEROBOT_DEFAULT_KEYS = ("timestamp", "frame_index", "episode_index", "index", "task_index")

ROBOT_TYPE = "magni"
SIDECAR_FILE = "meta/magni_episodes.jsonl"

OUTCOME_SUCCESS = "success"
OUTCOME_COLLISION = "collision"
OUTCOME_TIMEOUT = "timeout"
OUTCOME_STOPPED = "stopped"  # the operator saved the recording while the episode was still running
OUTCOMES = (OUTCOME_SUCCESS, OUTCOME_COLLISION, OUTCOME_TIMEOUT, OUTCOME_STOPPED)

SIDECAR_REQUIRED_KEYS = (
    "episode_index",  # index in the LeRobotDataset
    "length",  # number of frames
    "outcome",  # one of OUTCOMES
    "task",  # instruction string (identical to the LeRobot task of the episode)
    "split",  # scenario split, e.g. "train" or "train_multi"
    "scenario_index",  # layout index inside the split (the environment seed)
    "variant",  # start-pose / target variant inside the layout
    "layout_id",  # "<split>/<index>" - all variants of one layout share it
    "scenario",  # Scenario.to_dict() (privileged: obstacles, goals, start)
    "fps",  # recording rate (= control rate)
    "sim_time",  # simulated time (s) of every frame, length == "length"
    "pose",  # privileged world pose [x, y, yaw] of every frame, length == "length"
    "operator",  # who drove
    "synthetic",  # True only for instructor-generated data
    "sensors",  # EnvConfig.sensor_settings() at recording time
    "env_task_fingerprint",  # EnvConfig.task_fingerprint() at recording time
    "recorded_at",  # ISO wall-clock time
    "versions",  # magni_il / mujoco / lerobot / python versions
)

#: words that must never appear in the name of an observation feature (goal information is forbidden)
FORBIDDEN_FEATURE_WORDS = ("goal", "target", "distance", "dist_", "bearing", "pose", "position",
                           "heading", "privileged")


def read_sidecar(root: str | Path) -> list[dict[str, Any]]:
    """All sidecar records of the dataset at ``root`` (empty list if there is none)."""
    path = Path(root) / SIDECAR_FILE
    if not path.is_file():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
    return records


def append_sidecar(root: str | Path, record: dict[str, Any]) -> None:
    """Append one record (one line of JSON) to the sidecar of the dataset at ``root``."""
    path = Path(root) / SIDECAR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=_json_default) + "\n")


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "value"):  # enums
        return obj.value
    raise TypeError(f"not JSON serialisable: {type(obj)}")
