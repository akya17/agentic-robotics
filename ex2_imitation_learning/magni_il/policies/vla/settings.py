"""How a SmolVLA dataset and its checkpoints remember their inputs (provided).

A derived dataset made by ``scripts/make_vla_dataset.py`` stores its input
settings in ``meta/magni_vla.json``: the variant, the LiDAR summary settings
and the sensors it was recorded with. The deployment wrapper reads them back,
so a trained policy always receives its inputs exactly as it was trained.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...config import EnvConfig, VLAInputsConfig, apply_sensor_overrides, dataclass_from_dict, load_yaml, to_plain
from ...data.schema import IMAGE_KEY

LIDAR_IMAGE_KEY = "observation.images.lidar_bev"
SETTINGS_FILE = "meta/magni_vla.json"
RUN_SETTINGS_FILE = "magni_vla.json"
# dataset camera -> SmolVLA camera slot (smolvla_base has camera1, camera2, camera3)
RENAME_MAP = {IMAGE_KEY: "observation.images.camera1", LIDAR_IMAGE_KEY: "observation.images.camera2"}


@dataclass
class VLASettings:
    inputs: VLAInputsConfig
    sensors: dict[str, Any]  # EnvConfig.sensor_settings() of the recordings
    source_root: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"format": "magni_vla", "version": 1, "inputs": to_plain(self.inputs), "sensors": to_plain(self.sensors),
                "source_root": self.source_root, "rename_map": RENAME_MAP, "extra": to_plain(self.extra)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VLASettings":
        if d.get("format") != "magni_vla":
            raise ValueError("not a magni_vla settings file")
        inputs = dataclass_from_dict(VLAInputsConfig, VLAInputsConfig.upgrade(d["inputs"]), "inputs")
        inputs.validate()
        return cls(inputs, dict(d["sensors"]), str(d.get("source_root", "")), dict(d.get("extra") or {}))

    def env_config(self, env_path: str | Path | None = None) -> EnvConfig:
        """``configs/env.yaml`` with the sensors of the recordings."""
        from ...paths import DEFAULT_ENV_CONFIG

        return EnvConfig.from_dict(apply_sensor_overrides(load_yaml(env_path or DEFAULT_ENV_CONFIG), self.sensors,
                                                          where="magni_vla settings"))


def write_settings(path: str | Path, settings: VLASettings) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings.to_dict(), indent=1), encoding="utf-8")
    return path


def read_settings(path: str | Path) -> VLASettings:
    return VLASettings.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def find_settings(checkpoint: str | Path) -> VLASettings:
    """The settings of a fine-tuned checkpoint.

    Looks for ``magni_vla.json`` in the checkpoint folder and the folders above
    it (the training run), then in the dataset named by the checkpoint's
    ``train_config.json``.
    """
    checkpoint = Path(checkpoint)
    for folder in [checkpoint, *list(checkpoint.parents)[:4]]:
        if (folder / RUN_SETTINGS_FILE).is_file():
            return read_settings(folder / RUN_SETTINGS_FILE)
    train_cfg = checkpoint / "train_config.json"
    if train_cfg.is_file():
        root = (json.loads(train_cfg.read_text(encoding="utf-8")).get("dataset") or {}).get("root")
        if root and (Path(root) / SETTINGS_FILE).is_file():
            return read_settings(Path(root) / SETTINGS_FILE)
    raise FileNotFoundError(f"no {RUN_SETTINGS_FILE} for {checkpoint}: was it trained with scripts/train_smolvla.py "
                            f"on a dataset made by scripts/make_vla_dataset.py?")
