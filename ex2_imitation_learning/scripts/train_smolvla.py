#!/usr/bin/env python3
"""Task 4 - fine-tune SmolVLA on a derived dataset with LeRobot's lerobot-train.

    python scripts/train_smolvla.py --dataset data/magni_vla_C --name C
    python scripts/train_smolvla.py --dataset data/magni_vla_C --name smoke --steps 50  # a quick first test

Settings come from configs/vla.yaml). Only the training episodes of splits.json are used, so your
validation layouts stay untouched. The run goes to outputs/smolvla/<name>/ (lerobot-train refuses an
existing folder); its checkpoints are in checkpoints/<step>/pretrained_model. The first run
downloads the base model from Hugging Face.
"""
from __future__ import annotations

import argparse
import dataclasses
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import VLAConfig  # noqa: E402
from magni_il.dataset.splits import load_splits  # noqa: E402
from magni_il.paths import OUTPUTS_DIR, PROJECT_ROOT  # noqa: E402
from magni_il.policies.vla.launch import lerobot_train_args, local_base_model, training_episodes  # noqa: E402
from magni_il.policies.vla.settings import RUN_SETTINGS_FILE, SETTINGS_FILE, read_settings  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True, help="a folder made by scripts/make_vla_dataset.py")
    p.add_argument("--name", default=None, help="run name: outputs/smolvla/<name>")
    p.add_argument("--out", type=Path, default=None, help="run folder (overrides --name)")
    p.add_argument("--config", type=Path, default=None, help="default: configs/vla.yaml")
    p.add_argument("--splits", type=Path, default=None, help="default: <dataset>/splits.json")
    p.add_argument("--base", default=None, help="override vla.train.base_model")
    p.add_argument("--steps", type=int, default=None, help="override vla.train.steps")
    p.add_argument("--dry-run", action="store_true", help="print the lerobot-train command and stop")
    args = p.parse_args()
    if args.name is None and args.out is None:
        p.error("give --name (run in outputs/smolvla/<name>) or --out (run folder)")

    if not (args.dataset / SETTINGS_FILE).is_file():
        sys.exit(f"{args.dataset} was not made by scripts/make_vla_dataset.py ({SETTINGS_FILE} missing)")
    cfg = VLAConfig.from_yaml(args.config).train
    if args.steps is not None:
        cfg = dataclasses.replace(cfg, steps=args.steps, save_freq=min(cfg.save_freq, args.steps))
        cfg.validate()
    splits = load_splits(args.splits or args.dataset / "splits.json")
    episodes = training_episodes(args.dataset, splits["train"], cfg.episode_splits)
    out = args.out or OUTPUTS_DIR / "smolvla" / args.name
    if out.exists() and not args.dry_run:
        sys.exit(f"{out} already exists - choose another --name")
    settings = read_settings(args.dataset / SETTINGS_FILE)
    base = args.base or cfg.base_model
    if not args.dry_run:
        base = local_base_model(base)  # Windows: a local folder instead of a Hugging Face name
    targs = lerobot_train_args(args.dataset, out, cfg, episodes, repo_id=f"local/magni_vla_{settings.inputs.variant}",
                               job_name=f"smolvla_{args.name or out.name}", base_model=base)
    cmd = [sys.executable, "-m", "magni_il.policies.vla.launch", *targs]  # = lerobot-train, see launch.py
    print(f"variant {settings.inputs.variant}: {len(episodes)} training episodes -> {out}")
    shown = [a if not a.startswith("--dataset.episodes=") or len(a) < 200 else "--dataset.episodes=[...]" for a in cmd]
    print(" ".join(shown))
    if args.dry_run:
        return 0
    code = subprocess.call(cmd, cwd=PROJECT_ROOT)
    if out.is_dir():  # keep the input settings with the run (also after an interrupted run)
        shutil.copyfile(args.dataset / SETTINGS_FILE, out / RUN_SETTINGS_FILE)
        print(f"\ncheckpoints: {out / 'checkpoints'}\n"
              f"next:        python scripts/eval_policy.py --checkpoint {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
