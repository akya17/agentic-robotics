#!/usr/bin/env python3
"""Tasks 3 and 4 - watch a trained policy (ACT or SmolVLA) drive.

Writes a video of each episode, or shows the episodes live in the MuJoCo viewer.
The episodes are run as in eval_policy.py, so with the same options you watch
exactly the episodes it ran. Drawn on top: the driven path, the policy's latest prediction as the
path it would drive, and the target flag; beside it the robot camera, the episode details and the
commands.

    python scripts/visualize_policy.py --checkpoint outputs/act/k20/best.pt # videos of the first 3 validation episodes
    python scripts/visualize_policy.py --checkpoint outputs/act/k20/best.pt --live  # live, in a window (keys are shown in the window)
    python scripts/visualize_policy.py --checkpoint outputs/act/k20/best.pt --failures outputs/act/k20/eval_val_best_receding5.json # the episodes that failed in an eval_policy.py run
    python scripts/visualize_policy.py --checkpoint outputs/smolvla/C --scenario train_multi/00004 # one scenario, SmolVLA

Videos go to a ``videos`` folder next to the checkpoint (or ``--out``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import ExecutionConfig  # noqa: E402
from magni_il.eval import Evaluator  # noqa: E402
from magni_il.eval.selection import failed_episodes, plan_episodes, validation_group  # noqa: E402
from magni_il.eval.visualize import VIEWS, PolicyVisualizer  # noqa: E402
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


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--failures", type=Path, metavar="RESULTS_JSON", default=None,
                   help="the failed episodes of an eval_policy.py results file (default: the validation layouts)")
    p.add_argument("--episodes", type=int, default=None, help="as in eval_policy.py: at most this many")
    p.add_argument("--root", type=Path, default=None, help="the dataset (default: the training data)")
    p.add_argument("--extra-variants", type=int, default=0, help="as in eval_policy.py")
    p.add_argument("--repeat", type=int, default=1, help="SmolVLA: show this repeat of eval_policy.py --repeats")
    p.add_argument("--scenario", nargs="+", default=None, metavar="ID",
                   help="only these scenarios (ids as printed by eval_policy.py, e.g. train/00007)")
    p.add_argument("--show", type=int, default=None,
                   help="how many episodes to show (default: 3 for videos, all live)")
    p.add_argument("--execution", default=None, help="ACT: override the stored execution settings")
    p.add_argument("--n-action-steps", type=int, default=None, help="SmolVLA: actions executed per prediction")
    p.add_argument("--live", action="store_true", help="show the episodes in a window instead of writing videos")
    p.add_argument("--view", choices=VIEWS, default="topdown", help="whole arena, or following the robot")
    p.add_argument("--beams", action="store_true", help="draw the LiDAR beams")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    p.add_argument("--every", type=int, default=1, help="videos: draw every n-th control step (faster to make)")
    p.add_argument("--out", type=Path, default=None, help="videos: output folder")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat counts from 1")

    report = None
    if args.failures:
        report = json.loads(args.failures.read_text(encoding="utf-8"))
        info = report.get("info", {})
        if args.execution is None and report.get("kind") == "act" and info.get("execution"):
            execution = ExecutionConfig(**info["execution"])
        else:
            execution = parse_execution(args.execution)
        if args.n_action_steps is None and report.get("kind") == "smolvla" and "_n" in info.get("tag", ""):
            args.n_action_steps = int(info["tag"].rsplit("_n", 1)[1])
    else:
        execution = parse_execution(args.execution)

    lp = load_policy(args.checkpoint, device=args.device, execution=execution, n_action_steps=args.n_action_steps)
    evaluator = Evaluator(lp.env_cfg)
    print(f"{args.checkpoint}: {lp.description}")

    expected: dict[int, str] = {}
    if report is not None:
        if report.get("policy") and report["policy"] != lp.description:
            print(f"note: the results file was made with {report['policy']!r}")
        found = failed_episodes(report, evaluator)
        runs = [r for r, _ in found]
        expected = {i: outcome for i, (_, outcome) in enumerate(found)}
        if not runs:
            raise SystemExit(f"no failed episodes in {args.failures}")
    else:
        try:
            group = validation_group(lp, episodes=args.episodes, root=args.root, extra_variants=args.extra_variants)
        except ValueError as err:
            raise SystemExit(str(err))
        runs = plan_episodes([group], repeats=[args.repeat - 1])
    if args.scenario:
        wanted = set(args.scenario)
        keep = [i for i, r in enumerate(runs) if r.scenario.scenario_id in wanted]
        missing = wanted - {runs[i].scenario.scenario_id for i in keep}
        if missing:
            raise SystemExit(f"not among the selected episodes: {sorted(missing)}")
        runs, expected = [runs[i] for i in keep], {k: expected[i] for k, i in enumerate(keep) if i in expected}
    show = args.show if args.show is not None else (None if args.live or args.scenario or report else 3)
    if show is not None:
        per_group: dict[str, int] = {}
        keep = []
        for i, r in enumerate(runs):
            per_group[r.group] = per_group.get(r.group, 0) + 1
            if per_group[r.group] <= show:
                keep.append(i)
        runs, expected = [runs[i] for i in keep], {k: expected[i] for k, i in enumerate(keep) if i in expected}

    vis = PolicyVisualizer(evaluator, lp, view=args.view, beams=args.beams)

    def line(r, extra: str = "") -> str:
        return f"  {r.scenario_id:<22s} {r.outcome:<9s} {r.time:5.1f} s  {r.instruction!r}{extra}"

    try:
        if args.live:
            print(f"showing {len(runs)} episodes; keys are listed in the window, close it to quit")
            vis.live(runs, speed=args.speed, report=lambda r: print(line(r), flush=True))
        else:
            if args.out:
                folder = args.out
            elif report is not None:
                folder = args.failures.parent / "videos" / f"{args.failures.stem}_failures"
            else:
                base = args.checkpoint if args.checkpoint.is_dir() else args.checkpoint.parent
                stem = "" if args.checkpoint.is_dir() else f"{args.checkpoint.stem}_"
                folder = base / "videos" / f"val_{stem}{lp.info.get('tag', lp.kind)}"
            print(f"writing {len(runs)} videos to {folder}")
            for i, run in enumerate(runs):
                sid = run.scenario.scenario_id
                name = safe_name(sid if run.group == run.scenario.split else f"{run.group}_{sid}") + \
                    (f"_repeat{run.repeat + 1}" if run.repeat else "")
                result = vis.video(run, folder / f"{name}.mp4", every=args.every, speed=args.speed)
                note = ""
                if i in expected:
                    note = "  (as in the results file)" if result.outcome == expected[i] else \
                        f"  (the results file has {expected[i]} - other settings?)"
                print(line(result, note) + f"  -> {folder / (name + '.mp4')}", flush=True)
    finally:
        vis.close()
        evaluator.close()


if __name__ == "__main__":
    main()
