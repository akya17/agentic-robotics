"""Cross-platform helpers (viewer availability, MuJoCo version checks)."""
from __future__ import annotations

import os
import sys

import mujoco

from .. import MIN_MUJOCO_VERSION


def mujoco_version_tuple() -> tuple[int, ...]:
    parts = []
    for p in mujoco.__version__.split(".")[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def check_mujoco_version() -> None:
    if mujoco_version_tuple() < MIN_MUJOCO_VERSION:
        need = ".".join(map(str, MIN_MUJOCO_VERSION))
        raise RuntimeError(f"MuJoCo >= {need} is required, found {mujoco.__version__}")


def running_under_mjpython() -> bool:
    exe = os.path.basename(sys.executable).lower()
    return "mjpython" in exe or "mjpython" in os.environ.get("_", "").lower() or hasattr(sys, "_mjpython")


def ensure_viewer_supported() -> None:
    """Explain the macOS ``mjpython`` requirement before the viewer fails cryptically."""
    check_mujoco_version()
    if sys.platform == "darwin":
        try:
            from mujoco import viewer as _viewer  # noqa: F401

            if getattr(_viewer, "_MJPYTHON", None) is None:
                raise RuntimeError
        except RuntimeError:
            sys.exit(
                "On macOS the MuJoCo viewer must run under 'mjpython' (installed with the mujoco "
                "package).\nRun e.g.:  mjpython scripts/teleop_collect.py"
            )
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        sys.exit("No display found (DISPLAY/WAYLAND_DISPLAY unset). The interactive tools need a "
                 "desktop session; headless evaluation works without one.")
