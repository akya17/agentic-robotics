"""Task 3 - training ACT on your demonstrations.

``scripts/train_act.py`` calls :func:`train_act`, which ties together your
Task 2 data pipeline (splits, preprocessor, ``"act"`` loaders), the model, the
optimiser, offline and closed-loop validation and checkpointing.  The smaller
functions are specified separately so they can be checked on their own.

Offline validation uses the validation episodes of ``splits.json``;
closed-loop validation drives the policy in the **held-out layouts of your own
recordings** (:func:`magni_il.eval.validation_scenarios`).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from ...actions import ActionSpec
from ...config import ACTConfig, ACTModelConfig, ACTTrainConfig, DatasetConfig, EnvConfig
from ...data.schema import read_sidecar
from ...dataset.episodes import env_config_for_dataset
from ...dataset.loaders import make_dataloaders
from ...dataset.normalization import Preprocessor
from ...dataset.splits import load_splits
from ...eval.metrics import compute_metrics
from ...eval.runner import Evaluator, validation_scenarios
from ...paths import DEFAULT_REPO_ID
from .checkpoint import save_act_checkpoint
from .layers import resolve_device, set_seed
from .model import ACTModel, act_loss


@dataclass
class TrainResult:
    best_checkpoint: Path
    last_checkpoint: Path
    history: list[dict[str, Any]] = field(default_factory=list)


def select_episodes(root: str | Path, splits: dict[str, Sequence[int]], episode_splits: Sequence[str]
                    ) -> dict[str, list[int]]:
    """Restrict ``splits`` (``{"train": [...], "val": [...]}``, episode indices) to
    episodes recorded on one of ``episode_splits`` (the sidecar field ``split``,
    e.g. ``("train",)`` for single-goal episodes only).

    Returns ``{"train": [...], "val": [...]}`` in the original order.  Indices
    without a sidecar record are dropped.  ``ValueError`` if no training episode
    is left.
    """
    requested = set(episode_splits)
    if not requested:
        raise ValueError("episode_splits must not be empty")
    records: dict[int, str] = {}
    for record in read_sidecar(root):
        index = int(record["episode_index"])
        split = str(record["split"])
        if index in records:
            raise ValueError(f"duplicate sidecar entry for episode {index}")
        records[index] = split

    selected = {
        name: [int(index) for index in splits.get(name, ())
               if int(index) in records and records[int(index)] in requested]
        for name in ("train", "val")
    }
    if not selected["train"]:
        raise ValueError(f"no training episodes recorded on {sorted(requested)}")
    return selected


def build_model(cfg: ACTModelConfig, preprocessor: Preprocessor, env_cfg: EnvConfig, chunk_size: int) -> ACTModel:
    """An :class:`ACTModel` for the data the preprocessor produces.

    ``image_size`` = the preprocessor's image ``(height, width)``;
    ``lidar_beams`` = ``preprocessor.lidar.num_outputs``; ``lidar_circular`` =
    ``env_cfg.lidar.fov_deg >= 360``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    return ACTModel(cfg, chunk_size=chunk_size, image_size=(preprocessor.image.height, preprocessor.image.width),
                    lidar_beams=preprocessor.lidar.num_outputs,
                    lidar_circular=env_cfg.lidar.fov_deg >= 360.0)


def make_optimizer(model: ACTModel, cfg: ACTTrainConfig) -> torch.optim.AdamW:
    """``AdamW`` with two parameter groups, in this order:

    1. every trainable parameter **outside** ``model.image_encoder.backbone``, learning rate ``cfg.lr``;
    2. the trainable parameters of ``model.image_encoder.backbone``, learning rate ``cfg.lr_backbone``.

    Both use ``weight_decay=cfg.weight_decay``.  Parameters with
    ``requires_grad=False`` are left out.
    """
    backbone_parameters = list(model.image_encoder.backbone.parameters())
    backbone_ids = {id(parameter) for parameter in backbone_parameters}
    other = [parameter for parameter in model.parameters()
             if parameter.requires_grad and id(parameter) not in backbone_ids]
    backbone = [parameter for parameter in backbone_parameters if parameter.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": other, "lr": cfg.lr},
            {"params": backbone, "lr": cfg.lr_backbone},
        ],
        weight_decay=cfg.weight_decay,
    )


def lr_factor(step: int, cfg: ACTTrainConfig) -> float:
    """Learning-rate multiplier for optimiser step ``step`` (0-based): a linear warm-up
    ``min(1, (step + 1) / cfg.warmup_steps)``, then ``1``; always ``1`` if
    ``cfg.warmup_steps == 0``.  (Use it with ``torch.optim.lr_scheduler.LambdaLR``.)"""
    if cfg.warmup_steps == 0:
        return 1.0
    return min(1.0, (step + 1) / cfg.warmup_steps)


def train_step(model: ACTModel, batch: dict[str, Any], optimizer: torch.optim.Optimizer, cfg: ACTTrainConfig,
               device: torch.device | str) -> dict[str, float]:
    """One optimisation step on an ``"act"`` batch.

    ``model.train()``; move ``image``, ``lidar``, ``state``, ``actions`` and
    ``action_is_pad`` to ``device``; forward **with** the target actions (CVAE
    posterior); :func:`act_loss` with ``cfg.kl_weight``; ``optimizer.zero_grad()``,
    ``backward()``, clip the gradient norm to ``cfg.grad_clip``
    (``torch.nn.utils.clip_grad_norm_``), ``optimizer.step()``.

    Returns plain floats ``{"loss", "l1", "kl", "grad_norm"}`` (``grad_norm``:
    the total norm before clipping).
    """
    model.train()
    fields = ("image", "lidar", "state", "actions", "action_is_pad")
    missing = [name for name in fields if name not in batch]
    if missing:
        raise ValueError(f"ACT batch is missing fields: {missing}")
    values = {name: batch[name].to(device) for name in fields}
    values["action_is_pad"] = values["action_is_pad"].to(dtype=torch.bool)

    optimizer.zero_grad(set_to_none=True)
    output = model(values["image"], values["lidar"], values["state"],
                   values["actions"], values["action_is_pad"])
    losses = act_loss(output, values["actions"], values["action_is_pad"], cfg.kl_weight)
    losses["loss"].backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return {name: float(losses[name].detach().item()) for name in ("loss", "l1", "kl")} | {
        "grad_norm": float(torch.as_tensor(grad_norm).detach().item())
    }


@torch.no_grad()
def validate(model: ACTModel, loader, device: torch.device | str, max_batches: int | None = None
             ) -> dict[str, float]:
    """Offline validation as deployed: ``model.eval()``, predict with ``z = 0`` (no
    target actions given) and measure the L1 error to the targets.

    Returns ``{"val_l1": ...}``: the mean absolute error over **all non-padded**
    ``(sample, k)`` positions and both action dimensions of the first
    ``max_batches`` batches (all if ``None``), every position weighted equally
    (not a mean of per-batch means).  The model is left in evaluation mode.
    """
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be >= 1 or None")
    model.eval()
    total_error = 0.0
    total_values = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        image = batch["image"].to(device)
        lidar = batch["lidar"].to(device)
        state = batch["state"].to(device)
        target = batch["actions"].to(device)
        is_pad = batch["action_is_pad"].to(device=device, dtype=torch.bool)
        prediction = model(image, lidar, state).actions
        valid = ~is_pad
        if valid.any():
            total_error += float((prediction - target).abs()[valid].sum().item())
            total_values += int(valid.sum().item()) * int(target.shape[-1])
    if total_values == 0:
        raise ValueError("validation loader yielded no non-padded actions")
    return {"val_l1": total_error / total_values}


def train_act(root: str | Path, out_dir: str | Path, act_cfg: ACTConfig, ds_cfg: DatasetConfig, *,
              splits: dict[str, Sequence[int]] | None = None, env_cfg: EnvConfig | None = None,
              repo_id: str = DEFAULT_REPO_ID, device: str | None = None,
              log: Callable[[str], None] = print) -> TrainResult:
    """Train ACT on the dataset at ``root`` and write checkpoints to ``out_dir``.

    1. ``set_seed(act_cfg.train.seed)``; ``device = resolve_device(device or act_cfg.train.device)``;
       ``env_cfg`` defaults to ``env_config_for_dataset(root)`` and ``splits`` to
       ``load_splits(root / "splits.json")``; keep only ``act_cfg.train.episode_splits``
       (:func:`select_episodes`).
    2. Your Task 2 loaders: ``make_dataloaders(root, ds_cfg, ..., fmt="act", env_cfg=env_cfg,
       seed=act_cfg.train.seed, repo_id=repo_id)``; the chunk length is ``ds_cfg.chunk_size``.
    3. :func:`build_model` on ``device``, :func:`make_optimizer`, ``LambdaLR`` with :func:`lr_factor`.
    4. ``act_cfg.train.steps`` calls of :func:`train_step` (restart the training loader
       whenever it is exhausted; step the scheduler after every step).  Every
       ``log_every`` steps append ``{"step", "loss", "l1", "kl", "grad_norm", "lr"}``
       (means since the previous entry, ``lr`` of the first group) to the history and
       ``log`` a line.
    5. **Validation** (only if there are validation episodes), every ``val_every``
       steps and after the last step: :func:`validate` (``val_batches``) ->
       history entry ``{"step", "val_l1"}``.  **Closed loop**, if
       ``closed_loop_every > 0``: every ``closed_loop_every`` steps and after the last
       step, run an :class:`~magni_il.policies.act.policy.ACTPolicy` around the
       model (``act_cfg.execution``) with :class:`~magni_il.eval.runner.Evaluator`
       ``(env_cfg)`` on the first ``closed_loop_episodes`` of
       ``validation_scenarios(root, val_episodes, splits=episode_splits, env_cfg=env_cfg)``
       -> history entry ``{"step", "cl_success_rate", "cl_collision_rate"}`` (also
       compute ``val_l1`` at these steps).  Return the model to training mode afterwards.
    6. **Checkpoints** with :func:`~magni_il.policies.act.checkpoint.save_act_checkpoint`
       (``preprocessor``, ``act_cfg.execution``, ``env_cfg``; metadata at least
       ``step``, the latest validation results, ``root``, the training and
       validation episode lists, ``act_cfg.to_dict()``, ``ds_cfg.to_dict()``):
       ``out_dir/last.pt`` every ``checkpoint_every`` steps and after the last step;
       ``out_dir/best.pt`` whenever the selection score improves - with closed-loop
       validation the pair (``cl_success_rate`` higher, then ``val_l1`` lower) after
       each closed-loop run, otherwise ``val_l1`` (lower) after each validation.
       Without validation episodes ``best.pt`` is the final model.
    7. Write the history to ``out_dir/history.jsonl`` (one JSON object per line).

    Returns :class:`TrainResult`.
    """
    act_cfg.validate()
    ds_cfg.validate()
    run_root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(act_cfg.train.seed)
    dev = resolve_device(device or act_cfg.train.device)
    env_cfg = env_cfg or env_config_for_dataset(run_root)
    if splits is None:
        splits = load_splits(run_root / "splits.json")
    selected = select_episodes(run_root, splits, act_cfg.train.episode_splits)
    eligible_outcomes = set(ds_cfg.outcomes)
    outcomes = {int(record["episode_index"]): record.get("outcome") for record in read_sidecar(run_root)}
    selected = {
        name: [index for index in selected[name] if outcomes.get(index) in eligible_outcomes]
        for name in ("train", "val")
    }
    if not selected["train"]:
        raise ValueError(f"no training episodes remain with outcomes {sorted(eligible_outcomes)}")

    train_loader, val_loader, preprocessor = make_dataloaders(
        run_root, ds_cfg, selected, fmt="act", env_cfg=env_cfg,
        seed=act_cfg.train.seed, repo_id=repo_id)
    model = build_model(act_cfg.model, preprocessor, env_cfg, ds_cfg.chunk_size).to(dev)
    optimizer = make_optimizer(model, act_cfg.train)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_factor(step, act_cfg.train))

    train_episodes = list(selected["train"])
    val_episodes = list(selected["val"])
    has_validation = val_loader is not None and bool(val_episodes)
    use_closed_loop = has_validation and act_cfg.train.closed_loop_every > 0 \
        and act_cfg.train.closed_loop_episodes > 0
    latest_validation: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    best_score: tuple[float, float] | float | None = None
    loss_window: list[dict[str, float]] = []
    train_iter = iter(train_loader)
    evaluator: Evaluator | None = None
    start_time = time.perf_counter()

    def checkpoint_metadata(step: int) -> dict[str, Any]:
        return {
            "step": int(step),
            "validation": dict(latest_validation),
            "root": str(run_root),
            "train_episodes": train_episodes,
            "val_episodes": val_episodes,
            "act": act_cfg.to_dict(),
            "dataset": ds_cfg.to_dict(),
        }

    def save(path: Path, step: int) -> None:
        save_act_checkpoint(path, model, preprocessor=preprocessor, execution=act_cfg.execution,
                            env_cfg=env_cfg, metadata=checkpoint_metadata(step))

    try:
        for step in range(1, act_cfg.train.steps + 1):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                try:
                    batch = next(train_iter)
                except StopIteration as exc:
                    raise ValueError("training loader produced no batches") from exc

            lr_used = float(optimizer.param_groups[0]["lr"])
            loss_window.append(train_step(model, batch, optimizer, act_cfg.train, dev))
            scheduler.step()

            is_final = step == act_cfg.train.steps
            if step % act_cfg.train.log_every == 0 or is_final:
                means = {key: sum(item[key] for item in loss_window) / len(loss_window)
                         for key in ("loss", "l1", "kl", "grad_norm")}
                row = {"step": step, **means, "lr": lr_used}
                history.append(row)
                log(f"step {step}/{act_cfg.train.steps} loss={means['loss']:.5f} "
                    f"l1={means['l1']:.5f} kl={means['kl']:.5f} "
                    f"grad={means['grad_norm']:.3f} lr={lr_used:.3g} "
                    f"elapsed={time.perf_counter() - start_time:.1f}s")
                loss_window.clear()

            offline_due = has_validation and (step % act_cfg.train.val_every == 0 or is_final)
            closed_loop_due = use_closed_loop and (
                step % act_cfg.train.closed_loop_every == 0 or is_final)
            val_metrics: dict[str, float] | None = None
            if offline_due or closed_loop_due:
                assert val_loader is not None
                val_metrics = validate(model, val_loader, dev, act_cfg.train.val_batches)
                latest_validation.update(val_metrics)
                if offline_due:
                    history.append({"step": step, **val_metrics})
                    log(f"step {step}: val_l1={val_metrics['val_l1']:.5f}")

            if closed_loop_due:
                if evaluator is None:
                    evaluator = Evaluator(env_cfg)
                scenarios = validation_scenarios(
                    run_root, val_episodes, splits=act_cfg.train.episode_splits, env_cfg=env_cfg)
                scenarios = scenarios[:act_cfg.train.closed_loop_episodes]
                if not scenarios:
                    raise ValueError("closed-loop validation has no scenarios in the selected splits")
                from .policy import ACTPolicy

                policy = ACTPolicy(model, preprocessor, ActionSpec.from_control(env_cfg.control).low,
                                   ActionSpec.from_control(env_cfg.control).high,
                                   execution=act_cfg.execution, device=dev)
                results = evaluator.evaluate(
                    policy, scenarios,
                    progress=lambda result: log(
                        f"  closed-loop {result.scenario_id}: {result.outcome} "
                        f"({result.num_steps} steps)"))
                metrics = compute_metrics(results)
                latest_validation.update({
                    "cl_success_rate": float(metrics["success_rate"]),
                    "cl_collision_rate": float(metrics["collision_rate"]),
                    "cl_timeout_rate": float(metrics["timeout_rate"]),
                    "cl_num_episodes": int(metrics["num_episodes"]),
                })
                history.append({"step": step, "val_l1": float(val_metrics["val_l1"]),
                                "cl_success_rate": latest_validation["cl_success_rate"],
                                "cl_collision_rate": latest_validation["cl_collision_rate"]})
                log(f"step {step}: closed-loop success={latest_validation['cl_success_rate']:.3f} "
                    f"collision={latest_validation['cl_collision_rate']:.3f} "
                    f"val_l1={val_metrics['val_l1']:.5f}")

                score = (latest_validation["cl_success_rate"], -float(val_metrics["val_l1"]))
                if best_score is None or score > best_score:
                    best_score = score
                    save(out_dir / "best.pt", step)
                model.train()
            elif offline_due and not use_closed_loop:
                score = float(val_metrics["val_l1"])
                if best_score is None or score < best_score:
                    best_score = score
                    save(out_dir / "best.pt", step)

            if step % act_cfg.train.checkpoint_every == 0:
                save(out_dir / "last.pt", step)

        save(out_dir / "last.pt", act_cfg.train.steps)
        if not has_validation:
            save(out_dir / "best.pt", act_cfg.train.steps)
        elif not use_closed_loop and best_score is None:
            # Validation can be absent from the schedule only for malformed
            # zero-step configurations, which validate() rejects; keep a safe
            # final checkpoint if a custom loader yielded no usable batches.
            save(out_dir / "best.pt", act_cfg.train.steps)

        history_path = out_dir / "history.jsonl"
        history_path.write_text("".join(json.dumps(row, allow_nan=True) + "\n" for row in history),
                                encoding="utf-8")
    finally:
        if evaluator is not None:
            evaluator.close()

    return TrainResult(out_dir / "best.pt", out_dir / "last.pt", history)

