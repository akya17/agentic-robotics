#!/usr/bin/env python3
"""Task 2 - load one training batch through your loaders and show what the policy will see.

    python scripts/preview_batch.py                      # ACT format, splits from <root>/splits.json
    python scripts/preview_batch.py --fmt vla

Prints shapes, dtypes and value ranges of every field and writes batch.png
(preprocessed images converted back for display, LiDAR features).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from magni_il.config import DatasetConfig  # noqa: E402
from magni_il.data.schema import IMAGE_KEY, LIDAR_KEY  # noqa: E402
from magni_il.dataset.episodes import env_config_for_dataset  # noqa: E402
from magni_il.dataset.loaders import make_dataloaders  # noqa: E402
from magni_il.dataset.normalization import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from magni_il.dataset.splits import load_splits  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, DEFAULT_REPO_ID  # noqa: E402
from magni_il.sim.lidar import beam_angles  # noqa: E402
from magni_il.utils.plotting import plot_samples  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--config", type=Path, default=None, help="default: configs/dataset.yaml")
    p.add_argument("--splits", type=Path, default=None, help="default: <root>/splits.json")
    p.add_argument("--fmt", choices=["act", "vla"], default="act")
    p.add_argument("--out", type=Path, default=Path("batch.png"))
    args = p.parse_args()
    cfg = DatasetConfig.from_yaml(args.config)
    splits = load_splits(args.splits or args.root / "splits.json")
    train, val, pre = make_dataloaders(args.root, cfg, splits, fmt=args.fmt, repo_id=args.repo_id)
    print(f"train: {len(train.dataset)} samples in {len(train)} batches; "
          f"val: {len(val.dataset) if val else 0} samples")
    batch = next(iter(train))
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            f = v.float()
            print(f"  {k:28s} {str(tuple(v.shape)):18s} {str(v.dtype):14s} min {f.min():+.3f} max {f.max():+.3f} "
                  f"mean {f.mean():+.3f}")
        else:
            print(f"  {k:28s} {type(v).__name__} e.g. {v[0]!r}")
    img_key, lid_key = ("image", "lidar") if args.fmt == "act" else (IMAGE_KEY, LIDAR_KEY)
    imgs = batch[img_key][:4].clone()
    if args.fmt == "act" and pre.image.normalization == "imagenet":
        imgs = imgs * torch.tensor(IMAGENET_STD).view(3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    imgs = (imgs.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    lid = batch[lid_key][:4].numpy()
    raw_angles = beam_angles(env_config_for_dataset(args.root).lidar)
    angles = raw_angles.reshape(lid.shape[1], -1).mean(axis=1)  # centre of each (pooled) sector
    titles = [f"ep {int(e)} fr {int(f)}\n{t}" for e, f, t in zip(batch["episode_index"][:4],
                                                              batch["frame_index"][:4], batch["task"][:4])]
    print("wrote", plot_samples(imgs, lid, angles, titles, args.out))
    print("note: the LiDAR panel shows the values the policy receives (after preprocessing)")


if __name__ == "__main__":
    main()
