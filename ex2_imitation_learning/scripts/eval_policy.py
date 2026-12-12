#!/usr/bin/env python3
"""Tasks 3 and 4 - closed-loop validation of a trained policy (ACT or SmolVLA).

Runs the policy on the validation layouts of your own recordings (splits.json),
which were never trained on. Use it to choose checkpoints and settings:

    python scripts/eval_policy.py --checkpoint outputs/act/k20/best.pt --extra-variants 2
    python scripts/eval_policy.py --checkpoint outputs/act/k20/best.pt --execution receding:10
    python scripts/eval_policy.py --checkpoint outputs/smolvla/C --n-action-steps 25

An ACT checkpoint is a .pt file; a SmolVLA checkpoint is a lerobot-train run
folder (its newest checkpoint) or a ``pretrained_model`` folder. ``--execution``
(ACT) is ``open_loop``, ``receding:N`` or ``temporal_ensemble[:m]``;
``--n-action-steps`` (SmolVLA) sets how many actions of each prediction are
executed. Results go to a JSON file next to the checkpoint; ``--plot`` draws the
driven paths. To watch episodes, use scripts/visualize_policy.py with the same options.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import ExecutionConfig  # noqa: E402
from magni_il.eval import Evaluator, compute_metrics, format_metrics  # noqa: E402
from magni_il.eval.selection import validation_group  # noqa: E402
from magni_il.policies.loading import load_policy  # noqa: E402


def parse_execution(text: str | None) -> ExecutionConfig | None:
    if not text:
        return None
    d = ExecutionConfig()
    mode, _, arg = text.partition(":")
    if mode == "receding":
        return ExecutionConfig(mode=mode, n_exec=int(arg) if arg else d.n_exec, m=d.m)
    if mode == "temporal_ensemble":
        return ExecutionConfig(mode=mode, n_exec=d.n_exec, m=float(arg) if arg else d.m)
    if mode == "open_loop" and not arg:
        return ExecutionConfig(mode=mode, n_exec=d.n_exec, m=d.m)
    raise SystemExit(f"--execution: expected open_loop, receding:N or temporal_ensemble[:m], got {text!r}")


def results_path(checkpoint: Path, tag: str) -> Path:
    """Default results file: ``eval_val_[<checkpoint stem>_]<tag>.json`` next to the checkpoint."""
    base = checkpoint if checkpoint.is_dir() else checkpoint.parent
    stem = "" if checkpoint.is_dir() else f"{checkpoint.stem}_"
    return base / f"eval_val_{stem}{tag}.json"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--root", type=Path, default=None, help="the dataset (default: the training data)")
    p.add_argument("--extra-variants", type=int, default=0, help="new start poses per validation layout")
    p.add_argument("--episodes", type=int, default=None, help="at most this many episodes")
    p.add_argument("--execution", default=None, help="ACT: override the stored execution settings")
    p.add_argument("--n-action-steps", type=int, default=None, help="SmolVLA: actions executed per prediction")
    p.add_argument("--repeats", type=int, default=1, help="run every scenario this often (SmolVLA samples noise)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=None, help="results JSON (default: next to the checkpoint)")
    p.add_argument("--plot", type=Path, default=None, help="draw the driven paths into this PNG")
    args = p.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")

    lp = load_policy(args.checkpoint, device=args.device, execution=parse_execution(args.execution),
                     n_action_steps=args.n_action_steps)
    try:
        group = validation_group(lp, episodes=args.episodes, root=args.root, extra_variants=args.extra_variants)
    except ValueError as err:
        raise SystemExit(str(err))
    evaluator = Evaluator(lp.env_cfg)
    print(f"{args.checkpoint}: {lp.description}")
    print(f"validation: {len(group.scenarios)} scenarios from {args.root or lp.val_root}")

    def progress(r) -> None:
        print(f"  {r.scenario_id:<22s} {r.outcome:<9s} {r.time:5.1f} s  {r.policy_ms_mean:6.1f} ms/step  "
              f"{r.instruction!r}", flush=True)

    t0 = time.time()
    results = []
    for rep in range(args.repeats):
        if hasattr(lp.policy, "reseed"):
            lp.policy.reseed(rep)
        if args.repeats > 1:
            print(f"repeat {rep + 1}/{args.repeats}:")
        results += evaluator.evaluate(lp.policy, group.scenarios, record=args.plot is not None,
                                      progress=progress, repeat=rep)
    evaluator.close()

    print()
    m = compute_metrics(results)
    print(format_metrics(group.name, m))
    report = {"checkpoint": str(args.checkpoint), "policy": lp.description, "kind": lp.kind, "info": lp.info,
              "mode": "val", "repeats": args.repeats, "wall_time_s": time.time() - t0,
              "splits": {group.name: {"metrics": m, "episodes": [r.to_dict() for r in results]}}}
    out = args.out or results_path(args.checkpoint, lp.info.get("tag", lp.kind))
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"\nresults: {out}")
    if args.plot is not None:
        from magni_il.utils.plotting import plot_eval_trajectories

        plot_eval_trajectories(results, args.plot)
        print(f"paths:   {args.plot}")


if __name__ == "__main__":
    main()
