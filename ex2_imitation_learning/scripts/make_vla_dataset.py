#!/usr/bin/env python3
"""Task 4 - write the SmolVLA version of your dataset for one input variant.

    python scripts/make_vla_dataset.py                    # variant from configs/vla.yaml -> data/magni_vla_<variant>
    python scripts/make_vla_dataset.py --variant A
    python scripts/make_vla_dataset.py --variant B --out data/vla_B_test

Your recordings are read, never changed. Every variant gets its own folder;
make one per variant you train. Expect a few minutes per 10,000 frames
(images are decoded and stored again).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import VLAConfig  # noqa: E402
from magni_il.data.windows_fixes import apply_windows_fixes  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, DEFAULT_REPO_ID, PROJECT_ROOT  # noqa: E402
from magni_il.policies.vla.dataset import build_vla_dataset  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT, help="your recorded dataset")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--variant", choices=["A", "B", "C"], default=None, help="override vla.inputs.variant")
    p.add_argument("--config", type=Path, default=None, help="default: configs/vla.yaml")
    p.add_argument("--out", type=Path, default=None, help="default: data/magni_vla_<variant>")
    args = p.parse_args()
    apply_windows_fixes()

    inputs = VLAConfig.from_yaml(args.config).inputs
    if args.variant:
        inputs = dataclasses.replace(inputs, variant=args.variant)
        inputs.validate()
    out = args.out or PROJECT_ROOT / "data" / f"magni_vla_{inputs.variant}"
    if out.exists():
        sys.exit(f"{out} already exists - delete it or choose --out")
    build_vla_dataset(args.root, out, inputs, src_repo_id=args.repo_id, dst_repo_id=f"local/magni_vla_{inputs.variant}")
    print(f"next: python scripts/train_smolvla.py --dataset {out} --name {inputs.variant}")


if __name__ == "__main__":
    main()
