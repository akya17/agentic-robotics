"""Task 2 - preprocessing and normalisation of observations and actions.

One :class:`Preprocessor` turns raw dataset values into network inputs and
targets (and normalised actions back into ``[v, w]``). It is built from
``configs/dataset.yaml`` and, for ``mean_std`` normalisation, statistics of the
**training episodes only**; :meth:`Preprocessor.to_dict` stores everything that
defines it, so a trained policy can rebuild exactly the same transform at
evaluation time.

All transforms take and return ``torch.Tensor`` and work on any number of
leading batch dimensions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..actions import ActionSpec
from ..config import DatasetConfig, EnvConfig
from ..data.schema import ACTION_KEY, LIDAR_KEY, STATE_KEY

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STAT_KEYS = (LIDAR_KEY, STATE_KEY, ACTION_KEY)


class BoundsNormalizer:
    """Affine map of the box ``[low, high]`` onto ``[-1, 1]`` (per dimension).

    ``normalize(x) = 2 (x - low) / (high - low) - 1`` and ``denormalize`` its
    exact inverse.  Values outside the box map outside ``[-1, 1]`` (no clipping).
    ``low`` and ``high`` are 1-D sequences of equal length with ``high > low``
    everywhere (``ValueError`` otherwise).
    """

    def __init__(self, low: Sequence[float], high: Sequence[float]) -> None:
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)
        if (self.low.ndim != 1 or self.high.ndim != 1 or self.low.size == 0
                or self.low.shape != self.high.shape):
            raise ValueError("low and high must be non-empty 1-D sequences of equal length")
        if (not np.all(np.isfinite(self.low)) or not np.all(np.isfinite(self.high))
                or np.any(self.high <= self.low)):
            raise ValueError("bounds must be finite and high must be greater than low")

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.low.size:
            raise ValueError(f"last dimension must be {self.low.size}, got {x.shape[-1]}")
        low = torch.as_tensor(self.low, device=x.device, dtype=x.dtype)
        high = torch.as_tensor(self.high, device=x.device, dtype=x.dtype)
        return 2.0 * (x - low) / (high - low) - 1.0

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[-1] != self.low.size:
            raise ValueError(f"last dimension must be {self.low.size}, got {y.shape[-1]}")
        low = torch.as_tensor(self.low, device=y.device, dtype=y.dtype)
        high = torch.as_tensor(self.high, device=y.device, dtype=y.dtype)
        return (y + 1.0) * (high - low) / 2.0 + low

    def to_dict(self) -> dict[str, Any]:
        return {"type": "bounds", "low": self.low.tolist(), "high": self.high.tolist()}


class MeanStdNormalizer:
    """Standardisation ``(x - mean) / std`` with ``std`` floored at ``eps``.

    ``mean`` and ``std`` are 1-D sequences of equal length; ``denormalize`` is
    the exact inverse of ``normalize`` (with the floored std).
    """

    def __init__(self, mean: Sequence[float], std: Sequence[float], eps: float = 1e-6) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        raw_std = np.asarray(std, dtype=np.float32)
        self.eps = float(eps)
        if (self.mean.ndim != 1 or raw_std.ndim != 1 or self.mean.size == 0
                or self.mean.shape != raw_std.shape):
            raise ValueError("mean and std must be non-empty 1-D sequences of equal length")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(raw_std)):
            raise ValueError("mean and std must be finite")
        if np.any(raw_std < 0):
            raise ValueError("std values must be non-negative")
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and > 0")
        self.std = np.maximum(raw_std, self.eps).astype(np.float32)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.mean.size:
            raise ValueError(f"last dimension must be {self.mean.size}, got {x.shape[-1]}")
        mean = torch.as_tensor(self.mean, device=x.device, dtype=x.dtype)
        std = torch.as_tensor(self.std, device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[-1] != self.mean.size:
            raise ValueError(f"last dimension must be {self.mean.size}, got {y.shape[-1]}")
        mean = torch.as_tensor(self.mean, device=y.device, dtype=y.dtype)
        std = torch.as_tensor(self.std, device=y.device, dtype=y.dtype)
        return y * std + mean

    def to_dict(self) -> dict[str, Any]:
        return {"type": "mean_std", "mean": self.mean.tolist(), "std": self.std.tolist(), "eps": self.eps}


def normalizer_from_dict(d: dict[str, Any]) -> BoundsNormalizer | MeanStdNormalizer:
    """Rebuild a normaliser written by ``to_dict`` (provided)."""
    if d["type"] == "bounds":
        return BoundsNormalizer(d["low"], d["high"])
    if d["type"] == "mean_std":
        return MeanStdNormalizer(d["mean"], d["std"], d.get("eps", 1e-6))
    raise ValueError(f"unknown normaliser type {d['type']!r}")


class LidarPreprocessor:
    """Raw ranges ``(..., raw_beams)`` in metres -> normalised features ``(..., beams)``.

    1. non-finite readings become ``max_range``; then clip to ``[min_range, max_range]``;
    2. if ``beams`` is given, it must divide ``raw_beams`` (``ValueError`` otherwise):
       output beam ``i`` is the **minimum** of raw beams ``i*k ... i*k+k-1``
       (``k = raw_beams // beams``) - min-pooling keeps the closest obstacle of
       each sector, averaging would hide thin obstacles;
    3. ``mode="linear"``: ``r / max_range`` (in ``(0, 1]``); ``mode="inverse"``:
       ``min_range / r`` (in ``[min_range / max_range, 1]``, large for near obstacles).
       Other modes: ``ValueError``.

    The output is ``float32``.  :attr:`num_outputs` is the number of output beams.
    """

    def __init__(self, raw_beams: int, min_range: float, max_range: float, mode: str = "linear",
                 beams: int | None = None) -> None:
        if isinstance(raw_beams, bool) or int(raw_beams) != raw_beams or raw_beams < 1:
            raise ValueError(f"raw_beams must be a positive integer, got {raw_beams!r}")
        if not np.isfinite(min_range) or not np.isfinite(max_range) or min_range <= 0 or max_range <= min_range:
            raise ValueError("ranges must be finite with 0 < min_range < max_range")
        if mode not in ("linear", "inverse"):
            raise ValueError(f"unknown LiDAR normalisation mode {mode!r}")
        if beams is not None:
            if isinstance(beams, bool) or int(beams) != beams or beams < 1:
                raise ValueError(f"beams must be a positive integer or None, got {beams!r}")
            if raw_beams % beams:
                raise ValueError(f"beams ({beams}) must divide raw_beams ({raw_beams})")
        self.raw_beams = int(raw_beams)
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        self.mode = mode
        self.beams = None if beams is None else int(beams)

    @property
    def num_outputs(self) -> int:
        return self.raw_beams if self.beams is None else self.beams

    def __call__(self, ranges: torch.Tensor) -> torch.Tensor:
        if ranges.ndim < 1 or ranges.shape[-1] != self.raw_beams:
            got = ranges.shape[-1] if ranges.ndim else ()
            raise ValueError(f"last LiDAR dimension must be {self.raw_beams}, got {got}")
        x = ranges.to(dtype=torch.float32)
        x = torch.where(torch.isfinite(x), x, torch.full_like(x, self.max_range))
        x = x.clamp(min=self.min_range, max=self.max_range)
        if self.beams is not None and self.beams != self.raw_beams:
            pool = self.raw_beams // self.beams
            x = x.reshape(*x.shape[:-1], self.beams, pool).amin(dim=-1)
        if self.mode == "linear":
            x = x / self.max_range
        else:
            x = self.min_range / x
        return x.to(dtype=torch.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"raw_beams": self.raw_beams, "min_range": self.min_range, "max_range": self.max_range,
                "mode": self.mode, "beams": self.beams}


class ImagePreprocessor:
    """Camera images -> ``float32 (..., 3, height, width)`` network input.

    Accepts ``uint8 (..., H, W, 3)`` (values 0-255) or floating ``(..., 3, H, W)``
    already in ``[0, 1]`` (what LeRobot returns).  Steps: to float in ``[0, 1]``,
    channels first; resize to ``(height, width)`` with bilinear interpolation and
    antialiasing (``torch.nn.functional.interpolate``, ``align_corners=False``)
    unless the size already matches; then, for ``normalization="imagenet"``,
    subtract ``IMAGENET_MEAN`` and divide by ``IMAGENET_STD`` per channel
    (``"unit"``: nothing more).  Other values: ``ValueError``.
    """

    def __init__(self, height: int, width: int, normalization: str = "imagenet") -> None:
        if isinstance(height, bool) or int(height) != height or height < 1:
            raise ValueError(f"height must be a positive integer, got {height!r}")
        if isinstance(width, bool) or int(width) != width or width < 1:
            raise ValueError(f"width must be a positive integer, got {width!r}")
        if normalization not in ("imagenet", "unit"):
            raise ValueError(f"unknown image normalisation {normalization!r}")
        self.height = int(height)
        self.width = int(width)
        self.normalization = normalization

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim < 3:
            raise ValueError(f"image must have at least 3 dimensions, got {tuple(image.shape)}")
        if image.dtype == torch.uint8:
            if image.shape[-1] != 3:
                raise ValueError(f"uint8 images must end in (H, W, 3), got {tuple(image.shape)}")
            x = image.movedim(-1, -3).to(dtype=torch.float32) / 255.0
        elif image.is_floating_point():
            if image.shape[-3] != 3:
                raise ValueError(f"floating images must have (..., 3, H, W), got {tuple(image.shape)}")
            x = image.to(dtype=torch.float32)
            if not torch.all(torch.isfinite(x)) or torch.any(x < 0) or torch.any(x > 1):
                raise ValueError("floating images must contain finite values in [0, 1]")
        else:
            raise ValueError("images must be uint8 NHWC or floating NCHW tensors")

        leading = x.shape[:-3]
        old_h, old_w = x.shape[-2:]
        x = x.reshape(-1, 3, old_h, old_w)
        if (old_h, old_w) != (self.height, self.width):
            x = F.interpolate(x, size=(self.height, self.width), mode="bilinear", align_corners=False,
                               antialias=True)
        if self.normalization == "imagenet":
            mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            x = (x - mean) / std
        return x.reshape(*leading, 3, self.height, self.width).to(dtype=torch.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"height": self.height, "width": self.width, "normalization": self.normalization}


def compute_stats(dataset, episodes: Sequence[int]) -> dict[str, dict[str, list[float]]]:
    """Mean / std / min / max of LiDAR, state and action over the given episodes only.

    ``dataset`` is a ``LeRobotDataset``; read the tabular columns
    (``dataset.hf_dataset``, no video decoding) and use only rows whose
    ``episode_index`` is in ``episodes`` (``ValueError`` if that leaves no row).
    Returns ``{key: {"mean": [...], "std": [...], "min": [...], "max": [...]}}``
    for ``key`` in ``STAT_KEYS``, statistics per dimension, population std (ddof=0).
    LeRobot's own ``meta/stats.json`` covers *all* episodes - using it for
    normalisation would leak validation data into training.
    """
    selected_episodes = np.asarray(list(episodes), dtype=np.int64).reshape(-1)
    if selected_episodes.size == 0:
        raise ValueError("episodes must contain at least one episode index")

    columns = ["episode_index", *STAT_KEYS]
    try:
        table = dataset.hf_dataset.select_columns(columns).with_format("numpy")[:]
    except (AttributeError, KeyError, ValueError) as exc:
        raise ValueError(f"dataset is missing required statistic columns: {columns}") from exc
    episode_index = np.asarray(table["episode_index"]).reshape(-1)
    mask = np.isin(episode_index, selected_episodes)
    if not np.any(mask):
        raise ValueError("the selected episodes contain no dataset rows")

    result: dict[str, dict[str, list[float]]] = {}
    for key in STAT_KEYS:
        values = np.asarray(table[key])[mask].astype(np.float64, copy=False)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2 or not np.all(np.isfinite(values)):
            raise ValueError(f"{key} must contain finite per-frame vectors")
        result[key] = {
            "mean": values.mean(axis=0).tolist(),
            "std": values.std(axis=0, ddof=0).tolist(),
            "min": values.min(axis=0).tolist(),
            "max": values.max(axis=0).tolist(),
        }
    return result


class Preprocessor:
    """Everything between dataset values and the network (provided container).

    Use :func:`build_preprocessor` to create one.
    """

    def __init__(self, image: ImagePreprocessor, lidar: LidarPreprocessor,
                 state: BoundsNormalizer | MeanStdNormalizer, action: BoundsNormalizer | MeanStdNormalizer,
                 config: dict[str, Any] | None = None) -> None:
        self.image, self.lidar, self.state, self.action = image, lidar, state, action
        self.config = dict(config or {})

    def to_dict(self) -> dict[str, Any]:
        return {"image": self.image.to_dict(), "lidar": self.lidar.to_dict(), "state": self.state.to_dict(),
                "action": self.action.to_dict(), "config": self.config}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Preprocessor":
        return cls(ImagePreprocessor(**d["image"]), LidarPreprocessor(**d["lidar"]),
                   normalizer_from_dict(d["state"]), normalizer_from_dict(d["action"]), d.get("config"))

    def save(self, path: str | Path) -> None:
        import json

        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        import json

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_preprocessor(cfg: DatasetConfig, env_cfg: EnvConfig,
                       stats: dict[str, dict[str, list[float]]] | None = None) -> Preprocessor:
    """Create the :class:`Preprocessor` described by ``cfg``.

    * image: ``ImagePreprocessor(*cfg.image_size, cfg.image_normalization)``;
    * LiDAR: ``LidarPreprocessor`` with ``env_cfg.lidar`` (``num_beams``,
      ``min_range``, ``max_range``), ``cfg.lidar_normalization`` and ``cfg.lidar_beams``;
    * state and action: ``"bounds"`` -> :class:`BoundsNormalizer` with the robot's
      action limits ``ActionSpec.from_control(env_cfg.control)`` (``low``/``high``)
      for both; ``"mean_std"`` -> :class:`MeanStdNormalizer` from
      ``stats[STATE_KEY]`` / ``stats[ACTION_KEY]`` (``ValueError`` if ``stats`` is ``None``).

    ``Preprocessor.config`` is ``cfg.to_dict()``.
    """
    image = ImagePreprocessor(*cfg.image_size, normalization=cfg.image_normalization)
    lidar = LidarPreprocessor(env_cfg.lidar.num_beams, env_cfg.lidar.min_range, env_cfg.lidar.max_range,
                              mode=cfg.lidar_normalization, beams=cfg.lidar_beams)

    action_spec = ActionSpec.from_control(env_cfg.control)
    low, high = action_spec.low, action_spec.high

    def make_normalizer(kind: str, key: str) -> BoundsNormalizer | MeanStdNormalizer:
        if kind == "bounds":
            return BoundsNormalizer(low, high)
        if stats is None or key not in stats:
            raise ValueError(f"statistics for {key!r} are required for mean_std normalisation")
        try:
            return MeanStdNormalizer(stats[key]["mean"], stats[key]["std"])
        except KeyError as exc:
            raise ValueError(f"statistics for {key!r} must include mean and std") from exc

    state = make_normalizer(cfg.state_normalization, STATE_KEY)
    action = make_normalizer(cfg.action_normalization, ACTION_KEY)
    return Preprocessor(image, lidar, state, action, cfg.to_dict())
