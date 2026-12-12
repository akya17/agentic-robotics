#!/usr/bin/env python3
"""Task 2 - summarise a recorded dataset and draw overview plots.

    python scripts/inspect_dataset.py                          # data/magni_demos -> data/magni_demos/plots/
    python scripts/inspect_dataset.py --root data/other --out plots/

Writes overview.png (durations, outcomes, instructions, actions), trajectories.png
(recorded paths per layout, coloured by outcome) and frames.png (camera + LiDAR of
a few frames).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from magni_il.data.schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY  # noqa: E402
from magni_il.dataset.episodes import env_config_for_dataset, load_episode_table, open_dataset  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, DEFAULT_REPO_ID  # noqa: E402
from magni_il.sim.lidar import beam_angles  # noqa: E402
from magni_il.utils.plotting import (plot_dataset_overview, plot_episode_trajectories,  # noqa: E402
                                     plot_samples)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--out", type=Path, default=None, help="default: <root>/plots")
    p.add_argument("--frames", type=int, default=4, help="number of example frames")
    args = p.parse_args()
    out = args.out or args.root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    table = load_episode_table(args.root, args.repo_id)
    ds = open_dataset(args.root, args.repo_id)
    fps = float(ds.meta.fps)
    print(f"{len(table)} episodes, {ds.num_frames} frames ({ds.num_frames / fps / 60:.1f} min) at {fps:g} fps")
    print("splits   ", dict(Counter(e.split for e in table)))
    print("layouts  ", len({e.layout_id for e in table}))
    print("outcomes ", dict(Counter(e.outcome for e in table)))
    print("operators", dict(Counter(e.operator for e in table)))
    print("features ", {k: (v["dtype"], tuple(v["shape"])) for k, v in ds.meta.features.items()})
    acts = np.stack(ds.hf_dataset.select_columns([ACTION_KEY]).with_format("numpy")[ACTION_KEY])
    print(f"actions   v in [{acts[:, 0].min():+.2f}, {acts[:, 0].max():+.2f}] m/s, "
          f"w in [{acts[:, 1].min():+.2f}, {acts[:, 1].max():+.2f}] rad/s")
    print("wrote", plot_dataset_overview([e.length for e in table], [e.outcome for e in table],
                                         [e.task for e in table], acts, fps, out / "overview.png"))
    print("wrote", plot_episode_trajectories([e.meta for e in table], out / "trajectories.png"))
    env_cfg = env_config_for_dataset(args.root)
    idx = np.linspace(0, ds.num_frames - 1, args.frames).astype(int)
    items = [ds[int(i)] for i in idx]
    images = np.stack([(it[IMAGE_KEY].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for it in items])
    lidars = np.stack([it[LIDAR_KEY].numpy() for it in items])
    titles = [f"ep {int(it['episode_index'])} frame {int(it['frame_index'])}\n{it['task']}" for it in items]
    print("wrote", plot_samples(images, lidars, beam_angles(env_cfg.lidar), titles, out / "frames.png"))


if __name__ == "__main__":
    main()
