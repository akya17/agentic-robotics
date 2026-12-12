#!/usr/bin/env python3
"""Task 2 - check a recorded dataset (schema, goal leaks, timing, ranges, splits, images).

    python scripts/validate_dataset.py                       # data/magni_demos
    python scripts/validate_dataset.py --root data/other --no-images

Exit code 0 if there is no error (warnings are allowed), 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import EnvConfig  # noqa: E402
from magni_il.dataset.validate import validate_dataset  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, DEFAULT_REPO_ID  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--sensors", type=Path, default=None, help="default: configs/sensors.yaml")
    p.add_argument("--no-images", action="store_true", help="skip decoding camera frames")
    args = p.parse_args()
    report = validate_dataset(args.root, EnvConfig.from_yaml(sensors=args.sensors), repo_id=args.repo_id,
                              check_images=not args.no_images)
    print(report.summary())
    if report.bad_episodes():
        print(f"episodes with errors: {report.bad_episodes()}")
    print("OK" if report.ok else "FAILED")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
