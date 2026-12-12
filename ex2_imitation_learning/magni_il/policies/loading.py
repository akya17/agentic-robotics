"""Loading a trained policy for evaluation, ACT or SmolVLA (provided).

* an ACT checkpoint is a ``.pt`` file (``outputs/act/<name>/best.pt``);
* a SmolVLA checkpoint is the ``pretrained_model`` folder that ``lerobot-train``
  writes (``outputs/smolvla/<name>/checkpoints/<step>/pretrained_model``); the run
  folder or a ``checkpoints/<step>`` folder are accepted too.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import EnvConfig, ExecutionConfig
from .base import Policy


@dataclass
class LoadedPolicy:
    policy: Policy
    env_cfg: EnvConfig  # the sensors the policy was trained with
    kind: str  # "act" | "smolvla"
    description: str
    val_root: Path | None = None  # dataset whose validation layouts belong to this policy
    val_episodes: list[int] | None = None
    val_splits: list[str] | None = None  # recording splits of those episodes (None = all)
    info: dict[str, Any] = field(default_factory=dict)


def smolvla_checkpoint_dir(path: str | Path) -> Path:
    """The ``pretrained_model`` folder for a run folder, a step folder or the folder itself."""
    path = Path(path)
    candidates = [path, path / "pretrained_model", path / "checkpoints" / "last" / "pretrained_model"]
    if (path / "checkpoints").is_dir():
        steps = sorted(p for p in (path / "checkpoints").iterdir() if p.name.isdigit())
        if steps:
            candidates.append(steps[-1] / "pretrained_model")
    for c in candidates:
        if (c / "config.json").is_file() and (c / "model.safetensors").is_file():
            return c
    raise FileNotFoundError(f"{path} is not a SmolVLA checkpoint (no config.json + model.safetensors)")


def load_policy(path: str | Path, *, device: str = "auto", execution: ExecutionConfig | None = None,
                n_action_steps: int | None = None, seed: int = 0) -> LoadedPolicy:
    """Load an ACT (``.pt``) or SmolVLA (folder) checkpoint ready for :class:`~magni_il.eval.runner.Evaluator`."""
    from .act.layers import resolve_device

    path = Path(path)
    dev = resolve_device(device)
    if path.suffix == ".pt":
        from .act.checkpoint import load_act_checkpoint
        from .act.policy import ACTPolicy

        ck = load_act_checkpoint(path, dev)
        ex = execution or ck.execution
        policy = ACTPolicy(ck.model, ck.preprocessor, ck.action_low, ck.action_high, ex, dev)
        tag = {"open_loop": "open_loop", "receding": f"receding{ex.n_exec}",
               "temporal_ensemble": f"ensemble{ex.m:g}"}[ex.mode]
        root = ck.metadata.get("root")
        return LoadedPolicy(policy, ck.env_config(), "act", f"ACT K={ck.model.chunk_size} {tag}",
                            Path(root) if root else None, ck.metadata.get("val_episodes"),
                            ck.metadata.get("act", {}).get("train", {}).get("episode_splits"),
                            {"execution": ex.__dict__, "tag": tag})
    from .vla.policy import SmolVLAPolicyWrapper

    ckpt = smolvla_checkpoint_dir(path)
    policy = SmolVLAPolicyWrapper.from_checkpoint(ckpt, n_action_steps=n_action_steps, seed=seed, device=dev)
    s = policy.settings
    root = Path(s.source_root) if s.source_root else None
    val = None
    if root is not None and (root / "splits.json").is_file():
        from ..dataset.splits import load_splits

        val = load_splits(root / "splits.json")["val"]
    tag = f"{s.inputs.variant}_n{policy.n_action_steps}"
    return LoadedPolicy(policy, policy.env_cfg, "smolvla", f"SmolVLA variant {s.inputs.variant}, "
                        f"n_action_steps {policy.n_action_steps}", root, val, None,
                        {"checkpoint": str(ckpt), "tag": tag, "inputs": s.inputs.__dict__})
