"""Make LeRobot's dataset writing reliable on Windows (provided).

While a dataset is written, LeRobot keeps each episode's video and camera frames
in temporary folders and deletes them once they are saved. On Windows another
program (a virus scanner, the search indexer, an open Explorer window) often
looks at a new file for a moment, and deleting its folder then fails with
"WinError 32 ... being used by another process", which stops the recording.

:func:`apply_windows_fixes` makes LeRobot wait briefly and try again. If one of
LeRobot's own temporary folders (``tmp...``) or an empty folder still cannot be
deleted, it is left behind, deleted when the program ends if possible, and
reported; it holds nothing the dataset needs. Any other folder that cannot be
deleted still raises the error. On Linux and macOS nothing changes.

Call it once before writing a dataset; the recording tools already do.
"""
from __future__ import annotations

import atexit
import shutil
import sys
import time
from pathlib import Path

_ATTEMPTS = 12          # about 4 s of waiting in total
_FIRST_DELAY_S = 0.05
_MAX_DELAY_S = 0.5

_left_behind: list[Path] = []
_patched = False


def _may_leave(path: Path) -> bool:
    """A LeRobot temporary folder or a folder without files: safe to leave for later."""
    if not path.is_dir():
        return True
    return path.name.startswith("tmp") or not any(p.is_file() for p in path.rglob("*"))


def _rmtree_with_retries(path, *args, **kwargs):
    delay = _FIRST_DELAY_S
    for _ in range(_ATTEMPTS - 1):
        try:
            return shutil.rmtree(path, *args, **kwargs)
        except PermissionError:
            time.sleep(delay)
            delay = min(2 * delay, _MAX_DELAY_S)
    try:
        return shutil.rmtree(path, *args, **kwargs)
    except PermissionError:
        folder = Path(path)
        if not _may_leave(folder):
            raise
        _left_behind.append(folder)
        print(f"[magni_il] could not delete the temporary folder {folder} (another program has it "
              "open); trying again when the program ends", file=sys.stderr, flush=True)
        return None


def _clean_up_at_exit() -> None:
    remaining = []
    for folder in _left_behind:
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            remaining.append(folder)
    if remaining:
        print("[magni_il] these temporary folders are not needed by the dataset and can be deleted:\n  "
              + "\n  ".join(str(f) for f in remaining), file=sys.stderr, flush=True)


class _ShutilWithRetries:
    """``shutil`` as LeRobot sees it, with a patient ``rmtree``."""

    rmtree = staticmethod(_rmtree_with_retries)

    def __getattr__(self, name):
        return getattr(shutil, name)


def apply_windows_fixes(*, force: bool = False) -> bool:
    """Apply the fixes on Windows (or anywhere with ``force=True``); returns whether they are active."""
    global _patched
    if not (force or sys.platform == "win32"):
        return False
    if not _patched:
        from lerobot.datasets import dataset_writer, video_utils

        for module in (dataset_writer, video_utils):
            module.shutil = _ShutilWithRetries()
        atexit.register(_clean_up_at_exit)
        _patched = True
    return True
