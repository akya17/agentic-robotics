"""Building and running the ``lerobot-train`` command for SmolVLA (provided).

Fine-tuning itself is done by LeRobot's own training script. This module
turns ``configs/vla.yaml`` and your train/validation split into its
command-line arguments: the base model, your derived dataset, the training
episodes only (validation layouts stay untouched), the camera renaming and the
training settings. It also runs LeRobot's script with two small Windows
fixes (:func:`local_base_model`, :func:`run_lerobot_train`); on other
systems the run is exactly ``lerobot-train``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

from ...config import VLATrainConfig
from ...data.schema import read_sidecar
from .settings import LIDAR_IMAGE_KEY, RENAME_MAP, read_settings, SETTINGS_FILE


def training_episodes(root: str | Path, train_episodes: Sequence[int], splits: Sequence[str],
                      outcomes: Sequence[str] = ("success",)) -> list[int]:
    """``train_episodes`` (from ``splits.json``) recorded on one of ``splits`` with an allowed outcome."""
    rec = {int(r["episode_index"]): r for r in read_sidecar(root)}
    out = [int(e) for e in train_episodes
           if int(e) in rec and rec[int(e)]["split"] in set(splits) and rec[int(e)]["outcome"] in set(outcomes)]
    if not out:
        raise ValueError(f"no training episodes recorded on {list(splits)} with outcome in {list(outcomes)}")
    return out


def local_base_model(name: str, *, windows: bool | None = None) -> str:
    """The base model as ``lerobot-train`` can load it on this computer.

    On Windows, LeRobot 0.7 treats ``--policy.path`` as a file path, which turns a
    Hugging Face name such as ``lerobot/smolvla_base`` into ``lerobot\\smolvla_base``
    and makes the download fail.  There the model is downloaded first (or taken
    from the Hugging Face cache) and its local folder is used instead.  Elsewhere,
    and for a folder that exists, ``name`` is returned unchanged.
    """
    if windows is None:
        windows = os.name == "nt"
    if not windows or Path(name).is_dir():
        return name
    from huggingface_hub import snapshot_download

    return str(snapshot_download(repo_id=name))


def lerobot_train_args(root: str | Path, output_dir: str | Path, cfg: VLATrainConfig, episodes: Sequence[int], *,
                       repo_id: str, job_name: str, base_model: str | None = None) -> list[str]:
    """The arguments of ``lerobot-train`` (without the program name)."""
    root = Path(root).resolve()
    settings = read_settings(root / SETTINGS_FILE)
    rename = {k: v for k, v in RENAME_MAP.items() if k != LIDAR_IMAGE_KEY or settings.inputs.uses_lidar_image}
    args = [
        f"--policy.path={base_model or cfg.base_model}",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={root}",
        f"--dataset.episodes={json.dumps([int(e) for e in episodes], separators=(',', ':'))}",
        f"--rename_map={json.dumps(rename, separators=(',', ':'))}",
        f"--policy.n_action_steps={cfg.n_action_steps}",
        f"--policy.device={cfg.device}",
        "--policy.push_to_hub=false",
        f"--batch_size={cfg.batch_size}",
        f"--steps={cfg.steps}",
        f"--save_freq={cfg.save_freq}",
        f"--log_freq={cfg.log_freq}",
        f"--num_workers={cfg.num_workers}",
        f"--seed={cfg.seed}",
        f"--output_dir={Path(output_dir).resolve()}",
        f"--job_name={job_name}",
    ]
    return args + [str(a) for a in cfg.extra_args]


def run_lerobot_train() -> None:
    """Run ``lerobot-train`` with the command line of this process (``sys.argv[1:]``).

    The only difference from calling LeRobot directly: after saving a checkpoint,
    LeRobot points a ``last`` link at it, which Windows refuses without Developer
    Mode or administrator rights (``WinError 1314``) and which would end a finished
    run with an error.  Here that step is skipped with a note; the checkpoint itself
    is complete, and ``scripts/eval_policy.py`` finds the newest checkpoint by its
    step number, not through ``last``.
    """
    from lerobot.scripts import lerobot_train

    original = lerobot_train.update_last_checkpoint

    def update_last_checkpoint(checkpoint_dir: Path) -> None:
        try:
            original(checkpoint_dir)
        except OSError as err:
            print(f"note: the 'last' link was not created ({err}); checkpoint {checkpoint_dir} is complete")

    lerobot_train.update_last_checkpoint = update_last_checkpoint
    lerobot_train.main()


if __name__ == "__main__":  # python -m magni_il.policies.vla.launch --policy.path=... (used by train_smolvla.py)
    run_lerobot_train()
