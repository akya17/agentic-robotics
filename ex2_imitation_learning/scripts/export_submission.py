#!/usr/bin/env python3
"""Check your work and pack submission.zip.

    python scripts/export_submission.py --task 2                                   # Tasks 1-2
    python scripts/export_submission.py --task 3 --run outputs/act/k20 outputs/act/k1
    python scripts/export_submission.py --task 4 --run outputs/act/k20 outputs/act/k1 \\
        --vla-run outputs/smolvla/C outputs/smolvla/A outputs/smolvla/B

The script validates the dataset (it refuses to pack a dataset with errors),
checks that your splits are free of leakage, and writes submission.zip with:

    the files you implement (README.md, "What you implement") and your configs
    run/<name>/...        Task 3: per ACT run best.pt, history.jsonl, training.png, config.json and
                          its eval_val_*.json results; the FIRST run is your final policy
    vla_run/<name>/...    Task 4: per SmolVLA run its eval_val_*.json results, magni_vla.json and the
                          settings of its newest checkpoint (not the weights: hand those in as your
                          instructor says); the FIRST run is your final policy
    dataset/...           the LeRobotDataset incl. meta/magni_episodes.jsonl and splits.json
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import EnvConfig  # noqa: E402
from magni_il.dataset.episodes import load_episode_table  # noqa: E402
from magni_il.dataset.splits import check_no_leakage, load_splits  # noqa: E402
from magni_il.dataset.validate import validate_dataset  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, PROJECT_ROOT  # noqa: E402

TASK_FILES = {
    2: ["magni_il/teleop/controller.py", "magni_il/teleop/session.py", "magni_il/data/frames.py",
        "magni_il/data/instructions.py", "magni_il/data/recorder.py",
        "magni_il/dataset/episodes.py", "magni_il/dataset/validate.py", "magni_il/dataset/splits.py",
        "magni_il/dataset/normalization.py", "magni_il/dataset/transforms.py", "magni_il/dataset/loaders.py",
        "configs/sensors.yaml", "configs/teleop.yaml", "configs/dataset.yaml"],
    3: ["magni_il/policies/act/layers.py", "magni_il/policies/act/model.py", "magni_il/policies/act/executor.py", "magni_il/policies/act/policy.py",
        "magni_il/policies/act/train.py", "configs/act.yaml"],
    4: ["magni_il/policies/vla/features.py", "magni_il/policies/vla/dataset.py", "magni_il/policies/vla/policy.py",
        "configs/vla.yaml"],
}
RUN_FILES = ("best.pt", "history.jsonl", "training.png", "config.json")
VLA_CHECKPOINT_FILES = ("config.json", "train_config.json", "policy_preprocessor.json", "policy_postprocessor.json")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT, help="dataset directory")
    p.add_argument("--no-data", action="store_true", help="pack only the dataset metadata")
    p.add_argument("--task", type=int, choices=(2, 3, 4), default=4, help="pack Tasks 1-2, 1-3 or 1-4")
    p.add_argument("--run", type=Path, nargs="+", default=[], help="Task 3: ACT run directories, final one first")
    p.add_argument("--vla-run", type=Path, nargs="+", default=[],
                   help="Task 4: SmolVLA run directories, final one first")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "submission.zip")
    args = p.parse_args()
    code_files = [f for t in sorted(TASK_FILES) if t <= args.task for f in TASK_FILES[t]]
    missing = [f for f in code_files if not (PROJECT_ROOT / f).is_file()]
    if missing:
        print(f"missing files: {missing}")
        return 1
    extra: list[tuple[Path, Path]] = []  # (file, path in the zip)
    if args.task >= 3:
        if not args.run or not (args.run[0] / "best.pt").is_file():
            print("Task 3: --run must name the run directory of your final policy first (with best.pt)")
            return 1
        for run in args.run:
            files = [run / f for f in RUN_FILES if (run / f).is_file()] + sorted(run.glob("eval_val_*.json"))
            if not any(f.name.startswith("eval_val") for f in files):
                print(f"warning: no eval_val_*.json in {run} - run scripts/eval_policy.py first")
            extra += [(f, Path("run") / run.name / f.name) for f in files]
    if args.task >= 4:
        from magni_il.policies.loading import smolvla_checkpoint_dir

        if not args.vla_run:
            print("Task 4: --vla-run must name the lerobot-train run directories, final one first")
            return 1
        for run in args.vla_run:
            if not (run / "checkpoints").is_dir():
                print(f"Task 4: {run} is not a lerobot-train run directory")
                return 1
            ckpt = smolvla_checkpoint_dir(run)
            files = [ckpt / f for f in VLA_CHECKPOINT_FILES if (ckpt / f).is_file()]
            files += [f for f in [run / "magni_vla.json"] if f.is_file()] + sorted(run.glob("eval_val_*.json"))
            if not any(f.name.startswith("eval_val") for f in files):
                print(f"warning: no eval_val_*.json in {run} - run scripts/eval_policy.py first")
            extra += [(f, Path("vla_run") / run.name / f.name) for f in files]
    report = validate_dataset(args.root, EnvConfig.from_yaml())
    print(report.summary())
    if not report.ok:
        print("the dataset has errors - fix or remove those episodes first")
        return 1
    splits_file = args.root / "splits.json"
    if not splits_file.is_file():
        print(f"{splits_file} not found - run scripts/make_splits.py")
        return 1
    table = load_episode_table(args.root)
    check_no_leakage(load_splits(splits_file), table, EnvConfig.from_yaml().recordable_splits)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in code_files:
            zf.write(PROJECT_ROOT / f, f)
        for f, name in extra:
            zf.write(f, name)
        n = 0
        for path in sorted(args.root.rglob("*")):
            rel = path.relative_to(args.root)
            if not path.is_file() or rel.parts[0] == "plots":
                continue
            if args.no_data and rel.parts[0] in ("data", "videos", "images"):
                continue
            zf.write(path, Path("dataset") / rel)
            n += 1
    print(f"wrote {args.out}: {len(code_files)} code/config files, {len(extra)} run files, {n} dataset files, "
          f"{len(table)} episodes, {args.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
