#!/usr/bin/env python3
"""Draw top-down maps of generated scenarios (layouts, goal candidates, start poses).

    python scripts/preview_scenarios.py --split train --count 12 --out train.png
    python scripts/preview_scenarios.py --split train_multi --index 3 --variants 8 --out starts.png

The target goal is ringed in black and marked with a star; the title gives its
colour, the shortest path length and from how far (path length) it is in sight.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import EnvConfig  # noqa: E402
from magni_il.sim.scenario import ScenarioGenerator  # noqa: E402
from magni_il.utils.plotting import plot_scenarios  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="train")
    p.add_argument("--start", type=int, default=0, help="first layout index")
    p.add_argument("--count", type=int, default=12, help="number of layouts")
    p.add_argument("--index", type=int, default=None, help="show variants of this one layout instead")
    p.add_argument("--variants", type=int, default=8, help="with --index: number of start variants")
    p.add_argument("--out", type=Path, default=Path("scenarios.png"))
    args = p.parse_args()
    gen = ScenarioGenerator(EnvConfig.from_yaml())
    if args.index is not None:
        scs = [gen.generate(args.split, args.index, v) for v in range(args.variants)]
    else:
        scs = gen.generate_many(args.split, range(args.start, args.start + args.count))
    print("wrote", plot_scenarios(scs, args.out))


if __name__ == "__main__":
    main()
