"""Task 2 - PyTorch datasets and data loaders for chunked imitation learning.

Two output formats share one implementation:

* ``fmt="act"`` - normalised tensors for your own models (Task 3, ACT)::

      image          float32 (3, h, w)    preprocessed camera image
      lidar          float32 (n,)          preprocessed LiDAR
      state          float32 (2,)          normalised measured velocity
      actions        float32 (K, 2)        normalised actions a_t ... a_{t+K-1}
      action_is_pad  bool    (K,)          True where t+k is past the end of the episode
      task           str                   instruction
      episode_index, frame_index   int

* ``fmt="vla"`` - LeRobot key names and **physical units** for pretrained
  vision-language-action policies (Task 4), which normalise inputs themselves::

      observation.images.front  float32 (3, h, w) in [0, 1] (resized, not normalised)
      observation.lidar         float32 (N,)  metres (cleaned and clipped, all raw beams)
      observation.state         float32 (2,)  measured [v, w]
      action                    float32 (K, 2) [v, w]
      action_is_pad             bool    (K,)
      task                      str
      episode_index, frame_index   int

Padded chunk positions (``action_is_pad``) hold copies of the episode's last
action, as LeRobot returns them; losses must ignore them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from ..config import DatasetConfig, EnvConfig
from ..data.schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY, STATE_KEY, TASK_KEY
from ..paths import DEFAULT_REPO_ID
from .episodes import env_config_for_dataset, load_episode_table, open_dataset
from .normalization import ImagePreprocessor, Preprocessor, build_preprocessor, compute_stats
from .transforms import Augmenter

FORMATS = ("act", "vla")


class NavChunkDataset(Dataset):
    """Frames of selected episodes with the next ``chunk_size`` actions.

    Parameters
    ----------
    root, repo_id:
        The LeRobotDataset.
    episodes:
        Episode indices to use (non-empty, ``ValueError`` otherwise).  Open the
        dataset with exactly these episodes and with
        ``delta_timestamps = {ACTION_KEY: [k / fps for k in range(chunk_size)]}``
        (``fps`` of the dataset), so LeRobot returns the action chunk and
        ``action_is_pad`` for every frame.
    preprocessor:
        Turns raw values into network inputs (format ``"act"``); for ``"vla"`` only
        its image size and LiDAR ranges are used.
    chunk_size:
        ``K >= 1`` (``ValueError`` otherwise).
    augmenter:
        Applied to every sample's image (in ``[0, 1]``) and LiDAR (in metres) before
        preprocessing; ``None`` for validation data.
    fmt:
        ``"act"`` or ``"vla"`` (``ValueError`` otherwise), see the module docstring.

    ``len(dataset)`` is the number of frames of the selected episodes.
    """

    def __init__(self, root: str | Path, episodes: Sequence[int], preprocessor: Preprocessor, chunk_size: int,
                 *, augmenter: Augmenter | None = None, fmt: str = "act", repo_id: str = DEFAULT_REPO_ID) -> None:
        self.root, self.repo_id = Path(root), repo_id
        self.preprocessor, self.augmenter = preprocessor, augmenter
        self.chunk_size, self.fmt = int(chunk_size), fmt
        episode_indices = [int(i) for i in episodes]
        if not episode_indices:
            raise ValueError("episodes must not be empty")
        if len(set(episode_indices)) != len(episode_indices):
            raise ValueError("episodes must not contain duplicate indices")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if fmt not in FORMATS:
            raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")

        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(repo_id, root=self.root)
        fps = float(meta.fps)
        if fps <= 0:
            raise ValueError(f"dataset fps must be positive, got {fps}")
        delta_timestamps = {ACTION_KEY: [k / fps for k in range(self.chunk_size)]}
        self.dataset = open_dataset(self.root, self.repo_id, episodes=episode_indices,
                                    delta_timestamps=delta_timestamps)
        self._vla_image = ImagePreprocessor(preprocessor.image.height, preprocessor.image.width, "unit")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = self.dataset[i]
        image = torch.as_tensor(item[IMAGE_KEY])
        if image.dtype == torch.uint8:
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"expected uint8 image (H, W, 3), got {tuple(image.shape)}")
            image = image.movedim(-1, 0).to(torch.float32) / 255.0
        else:
            image = image.to(torch.float32)
            if image.ndim != 3 or image.shape[0] != 3:
                raise ValueError(f"expected floating image (3, H, W), got {tuple(image.shape)}")

        lidar = torch.as_tensor(item[LIDAR_KEY], dtype=torch.float32)
        state = torch.as_tensor(item[STATE_KEY], dtype=torch.float32)
        actions = torch.as_tensor(item[ACTION_KEY], dtype=torch.float32)
        if actions.shape != (self.chunk_size, 2):
            raise ValueError(f"expected action chunk ({self.chunk_size}, 2), got {tuple(actions.shape)}")
        if "action_is_pad" not in item:
            raise ValueError("LeRobot did not return action_is_pad for the requested action chunk")
        action_is_pad = torch.as_tensor(item["action_is_pad"], dtype=torch.bool).reshape(-1)
        if action_is_pad.shape != (self.chunk_size,):
            raise ValueError(f"expected action_is_pad ({self.chunk_size},), got {tuple(action_is_pad.shape)}")

        if self.augmenter is not None:
            image = self.augmenter.image(image)
            lidar = self.augmenter.lidar(lidar)

        if self.fmt == "act":
            image = self.preprocessor.image(image)
            lidar = self.preprocessor.lidar(lidar)
            state = self.preprocessor.state.normalize(state)
            actions = self.preprocessor.action.normalize(actions)
        else:
            image = self._vla_image(image)
            lidar = torch.where(torch.isfinite(lidar), lidar, torch.full_like(lidar, self.preprocessor.lidar.max_range))
            lidar = lidar.clamp(min=self.preprocessor.lidar.min_range, max=self.preprocessor.lidar.max_range)

        return {
            ("image" if self.fmt == "act" else IMAGE_KEY): image,
            ("lidar" if self.fmt == "act" else LIDAR_KEY): lidar,
            ("state" if self.fmt == "act" else STATE_KEY): state,
            ACTION_KEY if self.fmt == "vla" else "actions": actions,
            "action_is_pad": action_is_pad,
            "task": str(item[TASK_KEY]),
            "episode_index": int(torch.as_tensor(item["episode_index"]).item()),
            "frame_index": int(torch.as_tensor(item["frame_index"]).item()),
        }


def collate_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensors along a new batch dimension; ``str`` and ``int`` fields become lists / long tensors.

    Every sample must have the same keys.  ``task`` becomes a ``list[str]``,
    ``episode_index`` / ``frame_index`` ``int64`` tensors of shape ``(B,)``.
    """
    if not samples:
        raise ValueError("cannot collate an empty batch")
    keys = set(samples[0])
    for i, sample in enumerate(samples[1:], 1):
        if set(sample) != keys:
            raise ValueError(f"sample {i} has different keys from the first sample")

    batch: dict[str, Any] = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if all(isinstance(value, torch.Tensor) for value in values):
            try:
                batch[key] = torch.stack(values, dim=0)
            except RuntimeError as exc:
                raise ValueError(f"cannot stack field {key!r}: tensor shapes differ") from exc
        elif all(isinstance(value, str) for value in values):
            batch[key] = values
        elif all(isinstance(value, int) and not isinstance(value, bool) for value in values):
            batch[key] = torch.tensor(values, dtype=torch.int64)
        else:
            raise TypeError(f"field {key!r} must contain all tensors, strings or integers")
    return batch


def _seed_augmentation_worker(worker_id: int) -> None:
    """Give each training worker a reproducible, distinct augmentation stream."""
    worker = torch.utils.data.get_worker_info()
    if worker is not None:
        augmenter = getattr(worker.dataset, "augmenter", None)
        if augmenter is not None:
            augmenter.generator.manual_seed(torch.initial_seed())


def make_dataloaders(root: str | Path, cfg: DatasetConfig, splits: dict[str, Sequence[int]], *, fmt: str = "act",
                     env_cfg: EnvConfig | None = None, seed: int = 0, repo_id: str = DEFAULT_REPO_ID
                     ) -> tuple[DataLoader, DataLoader | None, Preprocessor]:
    """Training and validation loaders plus the preprocessor fitted on the training split.

    1. Keep only episodes of ``splits["train"]`` / ``splits["val"]`` whose outcome
       is in ``cfg.outcomes`` (episode table); ``ValueError`` if no training episode is left.
    2. ``env_cfg`` defaults to :func:`~magni_il.dataset.episodes.env_config_for_dataset`
       (the sensors the data was recorded with).
    3. If any normalisation is ``"mean_std"``: statistics with :func:`compute_stats`
       on the **training** episodes only; then :func:`build_preprocessor`.
    4. Training loader: :class:`NavChunkDataset` with an :class:`Augmenter`
       (``cfg.augmentation``, LiDAR ranges of ``env_cfg``, ``seed``), shuffled with a
       ``torch.Generator`` seeded with ``seed``; validation loader: no augmentation,
       no shuffling, or ``None`` if there are no validation episodes.  Both use
       ``cfg.batch_size``, ``cfg.num_workers``, ``cfg.chunk_size`` and :func:`collate_batch`.
    """
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    cfg.validate()
    if "train" not in splits or "val" not in splits:
        raise ValueError("splits must contain 'train' and 'val' episode lists")

    table = load_episode_table(root, repo_id)
    by_index = {episode.episode_index: episode for episode in table}
    allowed_outcomes = set(cfg.outcomes)

    def selected(indices: Sequence[int]) -> list[int]:
        return [int(i) for i in indices if int(i) in by_index and by_index[int(i)].outcome in allowed_outcomes]

    train_episodes = selected(splits["train"])
    val_episodes = selected(splits["val"])
    if not train_episodes:
        raise ValueError("no training episodes remain after filtering by cfg.outcomes")

    env_cfg = env_cfg or env_config_for_dataset(root)
    needs_stats = cfg.state_normalization == "mean_std" or cfg.action_normalization == "mean_std"
    stats = compute_stats(open_dataset(root, repo_id), train_episodes) if needs_stats else None
    preprocessor = build_preprocessor(cfg, env_cfg, stats)

    augmenter = Augmenter(cfg.augmentation, env_cfg.lidar.max_range, env_cfg.lidar.min_range, seed=seed)
    train_set = NavChunkDataset(root, train_episodes, preprocessor, cfg.chunk_size, augmenter=augmenter,
                                fmt=fmt, repo_id=repo_id)
    generator = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate_batch, generator=generator,
                              worker_init_fn=_seed_augmentation_worker if cfg.num_workers > 0 else None)

    val_loader = None
    if val_episodes:
        val_set = NavChunkDataset(root, val_episodes, preprocessor, cfg.chunk_size, augmenter=None,
                                  fmt=fmt, repo_id=repo_id)
        val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False,
                                num_workers=cfg.num_workers, collate_fn=collate_batch)
    return train_loader, val_loader, preprocessor
