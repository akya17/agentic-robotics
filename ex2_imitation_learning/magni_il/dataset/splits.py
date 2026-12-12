"""Task 2 - training / validation splits without leakage.
Both come from your recordings. Consecutive frames of one episode are nearly
identical and every start pose of one layout shows the same obstacles and
goals, so the split is made per **layout** (``layout_id``), never per frame or
per episode.
"""
from __future__ import annotations

import json
from collections import defaultdict
from operator import index as integer_index
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .episodes import EpisodeRecord


class LeakageError(ValueError):
    """Training and validation data share a layout, or an episode is misplaced."""


def split_by_layout(episodes: Sequence[EpisodeRecord], val_fraction: float, seed: int = 0
                    ) -> dict[str, list[int]]:
    """Assign whole layouts to ``"train"`` or ``"val"``, stratified by recording split.

    For every recording split ``s`` (``EpisodeRecord.split``, e.g. ``train`` and
    ``train_multi``) separately: take the sorted unique ``layout_id`` values of
    its episodes, shuffle them with ``np.random.default_rng(seed).permutation``
    (one fresh generator per split, created from ``seed`` and the split's
    position in the sorted list of split names: ``default_rng([seed, i])``), and
    put the first ``n_val = round(val_fraction * n_layouts)`` layouts into val -
    but at least one if ``val_fraction > 0`` and the split has at least two
    layouts, and never all of them.

    Returns ``{"train": [...], "val": [...]}`` with sorted episode indices; every
    episode appears exactly once.  ``val_fraction`` must be in ``[0, 1)``
    (``ValueError`` otherwise).
    """
    if not 0 <= val_fraction < 1:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction!r}")

    # Keep each recording split represented independently in validation.  A
    # fresh generator per split makes the result deterministic while avoiding
    # one split's number of layouts affecting another split's shuffle.
    layouts_by_split: dict[str, set[str]] = defaultdict(set)
    for episode in episodes:
        layouts_by_split[episode.split].add(episode.layout_id)

    val_layouts: set[str] = set()
    for split_position, split in enumerate(sorted(layouts_by_split)):
        layouts = sorted(layouts_by_split[split])
        n_layouts = len(layouts)
        n_val = int(round(val_fraction * n_layouts))
        if val_fraction > 0 and n_layouts >= 2:
            n_val = max(1, n_val)
        # A stratum must retain at least one training layout.
        n_val = min(n_val, max(0, n_layouts - 1))

        rng = np.random.default_rng([seed, split_position])
        permutation = rng.permutation(n_layouts)
        val_layouts.update(layouts[int(i)] for i in permutation[:n_val])

    train_indices: list[int] = []
    val_indices: list[int] = []
    for episode in episodes:
        destination = val_indices if episode.layout_id in val_layouts else train_indices
        destination.append(int(episode.episode_index))

    return {"train": sorted(train_indices), "val": sorted(val_indices)}


def check_no_leakage(splits: dict[str, Sequence[int]], episodes: Sequence[EpisodeRecord],
                     recordable_splits: Sequence[str]) -> None:
    """Raise :class:`LeakageError` unless ``splits`` is a clean partition.

    Conditions: ``splits`` has exactly the keys ``"train"`` and ``"val"``; every
    index refers to an episode of ``episodes`` and appears exactly once over both
    lists; no ``layout_id`` occurs in both; every episode in either list was
    recorded on one of ``recordable_splits``. Episodes of ``episodes`` that are in neither list are allowed
    (e.g. filtered failures).  The message names the first problem found.
    """
    if set(splits) != {"train", "val"}:
        raise LeakageError("splits must contain exactly the 'train' and 'val' keys")

    episode_by_index: dict[int, EpisodeRecord] = {}
    for episode in episodes:
        index = int(episode.episode_index)
        if index in episode_by_index:
            raise LeakageError(f"episode table contains duplicate episode index {index}")
        episode_by_index[index] = episode

    seen_indices: dict[int, str] = {}
    seen_layouts: dict[str, str] = {}
    allowed_splits = set(recordable_splits)

    # Check each listed index in order so the error points to the first
    # misplaced entry in the supplied partition.
    for name in ("train", "val"):
        for raw_index in splits[name]:
            try:
                index = integer_index(raw_index)
            except TypeError as exc:
                raise LeakageError(f"{name} contains invalid episode index {raw_index!r}") from exc
            if index not in episode_by_index:
                raise LeakageError(f"{name} refers to unknown episode index {index}")
            if index in seen_indices:
                raise LeakageError(
                    f"episode {index} appears more than once in {seen_indices[index]} and {name}")
            seen_indices[index] = name

            episode = episode_by_index[index]
            if episode.split not in allowed_splits:
                raise LeakageError(
                    f"episode {index} was recorded on non-recordable split {episode.split!r}")

            previous = seen_layouts.get(episode.layout_id)
            if previous is not None and previous != name:
                raise LeakageError(
                    f"layout {episode.layout_id!r} occurs in both {previous} and {name}")
            seen_layouts[episode.layout_id] = name


def save_splits(path: str | Path, splits: dict[str, Sequence[int]], meta: dict[str, Any] | None = None) -> None:
    """Write the splits (and how they were made) as JSON (provided)."""
    data = {"train": [int(i) for i in splits["train"]], "val": [int(i) for i in splits["val"]],
            "meta": meta or {}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_splits(path: str | Path) -> dict[str, list[int]]:
    """Read splits written by :func:`save_splits` (provided)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"train": [int(i) for i in data["train"]], "val": [int(i) for i in data["val"]]}
