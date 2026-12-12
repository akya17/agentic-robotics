"""Canonical file-system locations used throughout the package.

All paths are resolved relative to the project directory so that scripts work
from any working directory on Linux, macOS and Windows.
"""
from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_ROOT.parent

MAGNI_DIR: Path = PROJECT_ROOT.parent / "robots" / "magni"
MAGNI_XML: Path = MAGNI_DIR / "magni.xml"

CONFIG_DIR: Path = PROJECT_ROOT / "configs"
DEFAULT_ENV_CONFIG: Path = CONFIG_DIR / "env.yaml"          # task definition (fixed)
DEFAULT_SENSOR_CONFIG: Path = CONFIG_DIR / "sensors.yaml"   # camera / LiDAR settings (yours)
DEFAULT_INSTRUCTIONS: Path = CONFIG_DIR / "instructions.yaml"  # language templates (fixed)
DEFAULT_TELEOP_CONFIG: Path = CONFIG_DIR / "teleop.yaml"    # teleoperation settings (yours)
DEFAULT_DATASET_CONFIG: Path = CONFIG_DIR / "dataset.yaml"  # preprocessing / loading (yours)
DEFAULT_ACT_CONFIG: Path = CONFIG_DIR / "act.yaml"          # ACT model / training / execution (yours)
DEFAULT_VLA_CONFIG: Path = CONFIG_DIR / "vla.yaml"          # SmolVLA inputs / fine-tuning (yours)

DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_DATASET_ROOT: Path = DATA_DIR / "magni_demos"
DEFAULT_REPO_ID: str = "local/magni_demos"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"                # checkpoints and validation results
