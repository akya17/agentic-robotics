"""Task 2 - the episode table: LeRobot episode metadata joined with the sidecar."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..data.schema import read_sidecar
from ..paths import DEFAULT_REPO_ID


@dataclass(frozen=True)
class EpisodeRecord:
    """One recorded episode (provided)."""

    episode_index: int
    length: int  # frames
    task: str  # language instruction
    outcome: str
    split: str  # scenario split it was recorded on
    scenario_index: int  # environment seed (layout index inside the split)
    variant: int
    layout_id: str
    operator: str
    synthetic: bool
    meta: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)  # full sidecar record


class EpisodeTableError(ValueError):
    """LeRobot metadata and sidecar disagree."""


def open_dataset(root: str | Path, repo_id: str = DEFAULT_REPO_ID, **kwargs: Any):
    """Open the LeRobotDataset at ``root`` for reading (provided)."""
    from lerobot.datasets import LeRobotDataset

    return LeRobotDataset(repo_id, root=Path(root), **kwargs)


def load_episode_table(root: str | Path, repo_id: str = DEFAULT_REPO_ID) -> list[EpisodeRecord]:
    """All episodes of the dataset at ``root``, sorted by ``episode_index``.

    Builds one table with a row for each recorded episode. Each row combines the
    information LeRobot stores about the episode with the extra notes saved alongside it
    (the sidecar record), so each episode's details are in one place. The full extra
    notes are available for each episode.

    The table can't be built, and an error is raised, if:
    * an episode has no extra notes, or extra notes exist for an episode that isn't in
    the dataset,
    * the same episode appears more than once in the extra notes,
    * the episode length or its task differs between the two sources.
    """
    # TODO(student): join LeRobot metadata and sidecar
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    # load metadata from LeRobot
    meta = LeRobotDatasetMetadata(repo_id, root=Path(root))
    lerobot_eps: dict[int, tuple[int, list[str]]] = {}
    if meta.episodes is not None:
        for ep in meta.episodes:
            lerobot_eps[int(ep["episode_index"])] = (int(ep["length"]), list(ep["tasks"]))

    # read Sidecar, detect double entries
    sidecar: dict[int, dict[str, Any]] = {}
    for rec in read_sidecar(root):
        idx = int(rec["episode_index"])
        if idx in sidecar:
            raise EpisodeTableError(f"episode {idx} appears more than once in the sidecar")
        sidecar[idx] = rec

    only_lerobot = sorted(set(lerobot_eps) - set(sidecar))
    only_sidecar = sorted(set(sidecar) - set(lerobot_eps))
    if only_lerobot:
        raise EpisodeTableError(f"episodes without sidecar record: {only_lerobot}")
    if only_sidecar:
        raise EpisodeTableError(f"sidecar records for episodes not in the dataset: {only_sidecar}")

    # compare length and task, build table
    table: list[EpisodeRecord] = []
    for idx in sorted(lerobot_eps):
        length, tasks = lerobot_eps[idx]
        rec = sidecar[idx]

        if int(rec["length"]) != length:
            raise EpisodeTableError(
                f"episode {idx}: length {length} (LeRobot) vs {rec['length']} (sidecar)")
        if tasks != [rec["task"]]:
            raise EpisodeTableError(
                f"episode {idx}: task {tasks} (LeRobot) vs {rec['task']!r} (sidecar)")

        table.append(EpisodeRecord(
            episode_index=idx,
            length=length,
            task=rec["task"],
            outcome=rec["outcome"],
            split=rec["split"],
            scenario_index=int(rec["scenario_index"]),
            variant=int(rec["variant"]),
            layout_id=rec["layout_id"],
            operator=rec.get("operator", ""),
            synthetic=bool(rec.get("synthetic", False)),
            meta=rec,
        ))
    return table


def env_config_for_dataset(root: str | Path, env_path: str | Path | None = None):
    """``configs/env.yaml`` with the sensor settings the dataset was recorded with (provided).

    Training and evaluation must use the sensors of the data, not whatever
    ``configs/sensors.yaml`` says today.
    """
    from ..config import EnvConfig, apply_sensor_overrides, load_yaml
    from ..paths import DEFAULT_ENV_CONFIG

    records = read_sidecar(root)
    if not records:
        raise FileNotFoundError(f"no sidecar records in {root}")
    data = apply_sensor_overrides(load_yaml(env_path or DEFAULT_ENV_CONFIG), records[0]["sensors"],
                                  where=f"{root} sidecar")
    return EnvConfig.from_dict(data)
