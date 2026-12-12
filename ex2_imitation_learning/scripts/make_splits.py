#!/usr/bin/env python3
"""Task 2 - split the recorded episodes into training and validation sets by layout.

    python scripts/make_splits.py                               # writes data/magni_demos/splits.json
    python scripts/make_splits.py --val-fraction 0.2 --seed 1

"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import DatasetConfig, EnvConfig  # noqa: E402
from magni_il.dataset.episodes import load_episode_table  # noqa: E402
from magni_il.dataset.splits import check_no_leakage, save_splits, split_by_layout  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, DEFAULT_REPO_ID  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--config", type=Path, default=None, help="default: configs/dataset.yaml")
    p.add_argument("--val-fraction", type=float, default=None, help="override dataset.val_fraction")
    p.add_argument("--seed", type=int, default=None, help="override dataset.split_seed")
    p.add_argument("--out", type=Path, default=None, help="default: <root>/splits.json")
    args = p.parse_args()
    cfg = DatasetConfig.from_yaml(args.config)
    frac = cfg.val_fraction if args.val_fraction is None else args.val_fraction
    seed = cfg.split_seed if args.seed is None else args.seed
    table = load_episode_table(args.root, args.repo_id)
    splits = split_by_layout(table, frac, seed)
    env_cfg = EnvConfig.from_yaml()
    check_no_leakage(splits, table, env_cfg.recordable_splits)
    by_idx = {e.episode_index: e for e in table}
    for name in ("train", "val"):
        eps = [by_idx[i] for i in splits[name]]
        print(f"{name:5s}: {len(eps):4d} episodes, {sum(e.length for e in eps):6d} frames, "
              f"{len({e.layout_id for e in eps}):3d} layouts, outcomes {dict(Counter(e.outcome for e in eps))}")
    out = args.out or args.root / "splits.json"
    save_splits(out, splits, {"val_fraction": frac, "seed": seed})
    print("wrote", out)


if __name__ == "__main__":
    main()
