#!/usr/bin/env python3
"""Task 1 - drive the Magni with the keyboard and record demonstrations into a LeRobotDataset.

    python scripts/record_demos.py --operator alice                        # single-goal layouts
    python scripts/record_demos.py --operator bob --split train_multi      # multi-goal, language matters
    mjpython scripts/record_demos.py ...                                   # macOS

Keys (click the viewer window first):
    Up/Down     forward speed +/- v_step        Space      stop (v = w = 0)
    Left/Right  turn rate +/- w_step            Backspace  restart episode (same start)
    6 / 7 / 8   START / STOP+save / DISCARD     9          same layout, new start pose / target
    Enter       next layout
Recording NEVER starts automatically. Close the window to quit (the dataset is finalised then).

A gamepad can be used as well (--gamepad, needs pip install pygame): the left
stick drives, the buttons start/stop recording; see configs/gamepad.yaml and
check your pad first with python scripts/check_gamepad.py.

Re-running the tool with the same --root appends to the existing dataset (the
sensor settings must be the same). The bottom-right image is what the robot's
camera records.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import EnvConfig, InstructionConfig, TeleopConfig  # noqa: E402  (before mujoco)
from magni_il.data.frames import dataset_features  # noqa: E402
from magni_il.data.instructions import InstructionSampler  # noqa: E402
from magni_il.data.recorder import DemoRecorder  # noqa: E402
from magni_il.data.windows_fixes import apply_windows_fixes  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, DEFAULT_REPO_ID  # noqa: E402
from magni_il.sim import MagniNavEnv  # noqa: E402
from magni_il.teleop.controller import TeleopController  # noqa: E402
from magni_il.teleop.keys import KeyMap  # noqa: E402
from magni_il.teleop.session import TeleopSession  # noqa: E402
from magni_il.teleop.viewer import TeleopViewer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT, help="dataset directory")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--split", default="train", help="recordable split: train or train_multi")
    p.add_argument("--start-index", type=int, default=0, help="first layout (environment seed)")
    p.add_argument("--start-variant", type=int, default=0, help="first start pose / target variant")
    p.add_argument("--operator", required=True, help="your name / id, stored with every episode")
    p.add_argument("--teleop-config", type=Path, default=None, help="default: configs/teleop.yaml")
    p.add_argument("--sensors", type=Path, default=None, help="default: configs/sensors.yaml")
    p.add_argument("--instruction-seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=1.0, help="real-time factor (0.5 = half speed)")
    p.add_argument("--camera", choices=["chase", "topdown"], default="chase", help="viewer camera")
    p.add_argument("--no-beams", action="store_true", help="do not draw the LiDAR beams")
    p.add_argument("--no-preview", action="store_true", help="do not show the robot camera image")
    p.add_argument("--gamepad", action="store_true", help="also drive with a gamepad (needs pygame)")
    p.add_argument("--gamepad-config", type=Path, default=None, help="default: configs/gamepad.yaml")
    args = p.parse_args()
    apply_windows_fixes()

    env_cfg = EnvConfig.from_yaml(sensors=args.sensors)
    teleop_cfg = TeleopConfig.from_yaml(args.teleop_config)
    env = MagniNavEnv(env_cfg)
    recorder = DemoRecorder(args.root, dataset_features(env_cfg, teleop_cfg.use_videos),
                            fps=int(env_cfg.control.control_hz), repo_id=args.repo_id,
                            use_videos=teleop_cfg.use_videos, session_meta={"operator": args.operator})
    controller = TeleopController(env.action_spec, teleop_cfg)
    inputs = []
    if args.gamepad:
        from magni_il.teleop.gamepad import GamepadConfig, GamepadInput

        try:
            inputs.append(GamepadInput(GamepadConfig.from_yaml(args.gamepad_config),
                                       steps=(teleop_cfg.v_step, teleop_cfg.w_step), limits=controller.limits))
        except RuntimeError as err:  # pygame missing
            raise SystemExit(str(err))
    session = TeleopSession(env, controller, recorder,
                            InstructionSampler(InstructionConfig.from_yaml(), seed=args.instruction_seed),
                            split=args.split, start_index=args.start_index, start_variant=args.start_variant,
                            operator=args.operator, cfg=teleop_cfg)
    viewer = TeleopViewer(session, KeyMap.teleop(), realtime_factor=args.speed, camera=args.camera,
                          show_beams=not args.no_beams, camera_preview=not args.no_preview, inputs=inputs)
    viewer.run()
    env.close()


if __name__ == "__main__":
    main()
