"""ACT checkpoint format (provided).

One ``.pt`` file holds everything needed to run a trained policy without the
dataset or the configuration files: the model weights, its architecture and
constructor arguments, the **preprocessor** (so evaluation applies exactly the
transform used for training), the action limits and the execution settings.
Files are written with ``torch.save`` and read with ``weights_only=True`` (no
code is executed when a checkpoint is loaded).

==================  ==========================================================
key                 content
==================  ==========================================================
``format``          ``"magni_act"``
``version``         ``1``
``model_config``    ``ACTModelConfig`` as a dict
``model_kwargs``    ``chunk_size``, ``image_size``, ``lidar_beams``, ``lidar_circular``,
                    ``state_dim``, ``action_dim`` (attributes of the model)
``state_dict``      ``model.state_dict()``
``preprocessor``    ``Preprocessor.to_dict()``
``execution``       ``ExecutionConfig`` as a dict
``action_low``      ``[v_min, -w_max]`` of the robot
``action_high``     ``[v_max, w_max]``
``sensors``         sensor settings the training data was recorded with
                    (``EnvConfig.sensor_settings()``); evaluation recreates them
``metadata``        free-form (training step, validation results, dataset, ...)
==================  ==========================================================
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ...actions import ActionSpec
from ...config import ACTModelConfig, EnvConfig, ExecutionConfig, apply_sensor_overrides, dataclass_from_dict, \
    load_yaml, to_plain
from ...dataset.normalization import Preprocessor

FORMAT, VERSION = "magni_act", 1
MODEL_KWARGS = ("chunk_size", "image_size", "lidar_beams", "lidar_circular", "state_dim", "action_dim")


class CheckpointError(ValueError):
    pass


@dataclass
class ACTCheckpoint:
    model: torch.nn.Module  # ACTModel in evaluation mode
    preprocessor: Preprocessor
    model_config: ACTModelConfig
    execution: ExecutionConfig
    action_low: list[float]
    action_high: list[float]
    sensors: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def env_config(self, env_path: str | Path | None = None) -> EnvConfig:
        """``configs/env.yaml`` with the sensors this policy was trained with."""
        from ...paths import DEFAULT_ENV_CONFIG

        data = apply_sensor_overrides(load_yaml(env_path or DEFAULT_ENV_CONFIG), self.sensors, where="checkpoint")
        return EnvConfig.from_dict(data)


def _plain(value: Any) -> Any:
    """Tuples -> lists, recursively (``weights_only`` loading accepts plain containers only)."""
    value = to_plain(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def save_act_checkpoint(path: str | Path, model: torch.nn.Module, *, preprocessor: Preprocessor,
                        execution: ExecutionConfig, env_cfg: EnvConfig, metadata: dict[str, Any] | None = None
                        ) -> Path:
    """Write ``model`` (an ``ACTModel``) and everything needed to run it to ``path``.

    ``env_cfg`` is the environment of the training data (``env_config_for_dataset``):
    its sensor settings and action limits are stored.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {k: getattr(model, k) for k in MODEL_KWARGS}
    spec = ActionSpec.from_control(env_cfg.control)
    ckpt = {
        "format": FORMAT, "version": VERSION,
        "model_config": _plain(model.cfg), "model_kwargs": _plain(kwargs),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "preprocessor": _plain(preprocessor.to_dict()), "execution": _plain(execution),
        "action_low": [float(v) for v in spec.low], "action_high": [float(v) for v in spec.high],
        "sensors": _plain(env_cfg.sensor_settings()), "metadata": _plain(metadata or {}),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)  # never leave a half-written checkpoint behind
    return path


def load_act_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> ACTCheckpoint:
    """Rebuild the model (evaluation mode, on ``device``) and the preprocessor from ``path``.

    The model is rebuilt from the stored configuration (``build_image_backbone``
    included) and then receives the stored weights.
    """
    from .model import ACTModel

    try:
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(f"cannot read {path}: {exc}") from exc
    if not isinstance(ckpt, dict) or ckpt.get("format") != FORMAT or ckpt.get("version") != VERSION:
        raise CheckpointError(f"{path} is not a {FORMAT} v{VERSION} checkpoint")
    cfg = dataclass_from_dict(ACTModelConfig, ACTModelConfig.upgrade(ckpt["model_config"]))
    kwargs = dict(ckpt["model_kwargs"])
    kwargs["image_size"] = tuple(kwargs["image_size"])
    model = ACTModel(cfg, **kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    return ACTCheckpoint(model=model, preprocessor=Preprocessor.from_dict(ckpt["preprocessor"]),
                         model_config=cfg,
                         execution=dataclass_from_dict(ExecutionConfig, ckpt["execution"]),
                         action_low=list(ckpt["action_low"]), action_high=list(ckpt["action_high"]),
                         sensors=dict(ckpt["sensors"]), metadata=dict(ckpt.get("metadata") or {}))
