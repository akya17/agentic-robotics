#!/usr/bin/env python3
"""Task 3 - train ACT on your demonstrations.

    python scripts/train_act.py --name k20                     # outputs/act/k20/{best,last}.pt
    python scripts/train_act.py --name k1 --chunk-size 1       # the same without chunking
    python scripts/train_act.py --name quick --steps 500 --device cpu

Settings come from configs/act.yaml and configs/dataset.yaml (preprocessing, chunk length, batches);
the run directory receives the checkpoints, history.jsonl, the configuration used and training.png.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import ACTConfig, DatasetConfig  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, DEFAULT_REPO_ID, OUTPUTS_DIR  # noqa: E402
from magni_il.policies.act.train import train_act  # noqa: E402
from magni_il.utils.plotting import plot_training_history  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT, help="the dataset")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--name", default=None, help="run name: outputs/act/<name>")
    p.add_argument("--out", type=Path, default=None, help="run directory (overrides --name)")
    p.add_argument("--config", type=Path, default=None, help="default: configs/act.yaml")
    p.add_argument("--dataset-config", type=Path, default=None, help="default: configs/dataset.yaml")
    p.add_argument("--splits", type=Path, default=None, help="default: <root>/splits.json")
    p.add_argument("--chunk-size", type=int, default=None, help="override dataset.chunk_size")
    p.add_argument("--steps", type=int, default=None, help="override act.train.steps")
    p.add_argument("--seed", type=int, default=None, help="override act.train.seed")
    p.add_argument("--device", default=None, help="override act.train.device (auto, cpu, cuda, mps)")
    args = p.parse_args()
    if args.name is None and args.out is None:
        p.error("give --name (run in outputs/act/<name>) or --out (run directory)")

    act_cfg = ACTConfig.from_yaml(args.config)
    ds_cfg = DatasetConfig.from_yaml(args.dataset_config)
    train_over = {k: v for k, v in (("steps", args.steps), ("seed", args.seed)) if v is not None}
    if train_over:
        act_cfg = dataclasses.replace(act_cfg, train=dataclasses.replace(act_cfg.train, **train_over))
        act_cfg.validate()
    if args.chunk_size is not None:
        ds_cfg = dataclasses.replace(ds_cfg, chunk_size=args.chunk_size)
        ds_cfg.validate()
    out = args.out or OUTPUTS_DIR / "act" / args.name
    if (out / "last.pt").exists():
        sys.exit(f"{out} already contains a run - choose another --name or --out")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"act": act_cfg.to_dict(), "dataset": ds_cfg.to_dict(),
                                                 "root": str(args.root)}, indent=1), encoding="utf-8")
    splits = None
    if args.splits is not None:
        from magni_il.dataset.splits import load_splits

        splits = load_splits(args.splits)
    res = train_act(args.root, out, act_cfg, ds_cfg, splits=splits, repo_id=args.repo_id, device=args.device)
    plot_training_history(res.history, out / "training.png")
    print(f"best checkpoint: {res.best_checkpoint}\nlast checkpoint: {res.last_checkpoint}\n"
          f"curves:          {out / 'training.png'}\n"
          f"next:            python scripts/eval_policy.py --checkpoint {res.best_checkpoint}")


if __name__ == "__main__":
    main()
