"""Imitation learning for mobile-robot navigation with the Magni robot (MuJoCo + LeRobot)."""
import importlib.util as _ilu
import sys as _sys

__version__ = "2.0.0"

MIN_MUJOCO_VERSION = (3, 17, 0)

# Mesa's software OpenGL (llvmpipe: MUJOCO_GL=osmesa, or a Linux desktop without a GPU driver)
# bundles LLVM.  Triton - shipped with the CUDA builds of PyTorch on Linux and imported lazily by
# torchvision - bundles another LLVM, and importing it *after* Mesa was loaded segfaults.
# Importing it first is safe, so do that whenever Triton is installed.  This works as long as
# ``magni_il`` is imported before ``mujoco`` (all provided scripts do that).
if _sys.platform.startswith("linux") and "mujoco" not in _sys.modules:
    try:
        if _ilu.find_spec("triton") is not None:
            import torch._dynamo  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
