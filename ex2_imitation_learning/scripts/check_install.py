#!/usr/bin/env python3
"""Verify the installation: versions, model, physics, LiDAR, camera, LeRobot datasets, viewer.

    python scripts/check_install.py
    MUJOCO_GL=osmesa python scripts/check_install.py    # headless Linux (or MUJOCO_GL=egl with a GPU)
"""
from __future__ import annotations

import os
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    from magni_il.config import EnvConfig  # first: see the note on headless rendering in magni_il/__init__.py

    import mujoco
    import numpy as np
    import torch

    from magni_il.sim import MagniNavEnv
    from magni_il.utils.platform import check_mujoco_version

    ok = True
    print(f"python {platform.python_version()} on {platform.platform(terse=True)}")
    print(f"mujoco {mujoco.__version__}, torch {torch.__version__}, numpy {np.__version__}")
    if sys.version_info < (3, 12):
        print("Python >= 3.12 is required by LeRobot 0.7")
        ok = False
    check_mujoco_version()
    cfg = EnvConfig.from_yaml()
    print(f"sensors (configs/sensors.yaml): {cfg.sensor_settings()}")
    t = time.perf_counter()
    env = MagniNavEnv(cfg, camera=False)
    print(f"model built in {time.perf_counter() - t:.2f}s: {env.model.nbody} bodies, {env.model.nmesh} meshes, "
          f"physics {1 / env.model.opt.timestep:.0f} Hz, control {cfg.control.control_hz:g} Hz")
    raw, _ = env.reset(split="train", index=0)
    t = time.perf_counter()
    for _ in range(40):
        if env.step(np.array([0.3, 0.0])).done:
            break
    dt = (time.perf_counter() - t) / max(env.step_count, 1)
    print(f"LiDAR {raw.lidar.shape[0]} beams, min {raw.lidar.min():.2f} m; {1e3 * dt:.2f} ms per control step")
    try:
        cam_env = MagniNavEnv(cfg)
        raw, _ = cam_env.reset(split="train", index=0)
        t = time.perf_counter()
        img = raw.image
        print(f"camera OK: {img.shape} image, mean {img.mean():.0f}, {1e3 * (time.perf_counter() - t):.0f} ms "
              f"(first frame incl. GL context; MUJOCO_GL={os.environ.get('MUJOCO_GL', 'default')})")
        cam_env.close()
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"camera rendering FAILED: {type(exc).__name__}: {exc}\n"
              "  headless Linux: install libosmesa6 and run with MUJOCO_GL=osmesa (see README.md)")
    try:
        import lerobot
        from lerobot.datasets import LeRobotDataset

        from magni_il.data.windows_fixes import apply_windows_fixes

        apply_windows_fixes()
        print(f"lerobot {lerobot.__version__}")
        for use_videos in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                feats = {"observation.images.front": {"dtype": "video" if use_videos else "image",
                                                      "shape": (32, 48, 3), "names": ["height", "width", "channels"]},
                         "action": {"dtype": "float32", "shape": (2,), "names": ["v", "w"]}}
                ds = LeRobotDataset.create(repo_id="local/check", root=Path(tmp) / "ds", fps=20, features=feats,
                                           use_videos=use_videos)
                for i in range(10):
                    ds.add_frame({"observation.images.front": np.full((32, 48, 3), 20 * i, np.uint8),
                                  "action": np.zeros(2, np.float32), "task": "check"})
                ds.save_episode()
                ds.finalize()
                item = LeRobotDataset("local/check", root=Path(tmp) / "ds")[9]
                print(f"LeRobotDataset with {'MP4 video' if use_videos else 'PNG image'} storage OK "
                      f"(frame mean {255 * float(item['observation.images.front'].mean()):.0f}, expected 180)")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"LeRobot dataset check FAILED: {type(exc).__name__}: {exc}\n"
              "  pip install -r requirements.txt; if only video storage fails, set use_videos: false "
              "in configs/teleop.yaml")
    try:
        import transformers

        from lerobot.policies.smolvla import SmolVLAPolicy  # noqa: F401

        print(f"SmolVLA support OK (transformers {transformers.__version__}); the model itself is downloaded "
              f"from Hugging Face on first use")
    except Exception as exc:  # noqa: BLE001
        print(f"SmolVLA support missing (needed for Task 4 only): {exc}\n  pip install -r requirements.txt")
    try:
        import mujoco.viewer  # noqa: F401

        has_display = sys.platform != "linux" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        hint = " (macOS: run the interactive tools with 'mjpython')" if sys.platform == "darwin" else ""
        print(f"viewer module available; display {'found' if has_display else 'NOT found'}{hint}")
    except Exception as exc:  # noqa: BLE001
        print(f"viewer unavailable: {exc}")
    print("OK" if ok else "PROBLEMS FOUND (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
