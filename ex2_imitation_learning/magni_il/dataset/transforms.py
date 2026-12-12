"""Task 2 - training-time data augmentation.

Augmentation is applied to **training** samples only, on raw values (images in
``[0, 1]``, LiDAR in metres) *before* normalisation; validation samples and the
recorded data are never changed. Actions are never augmented.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import AugmentationConfig


class Augmenter:
    """Random image and LiDAR perturbations of one sample.

    Parameters: ``cfg`` (strengths, see ``configs/dataset.yaml``), ``max_range`` /
    ``min_range`` of the LiDAR (m) and ``seed`` for the internal ``torch.Generator``
    - two augmenters with the same seed applied to the same inputs in the same
    order produce identical outputs.

    image(x): takes a camera image (values from 0 to 1) and returns a new, slightly
    changed copy of the same size. Each time it is called, it makes small random
    changes to make the policy less sensitive to exact lighting and framing:
    - it nudges the picture a few pixels in a random direction,
    - it varies the brightness, the contrast and how colourful the image looks,
    each by a small random amount within limits set in the configuration.

    lidar(r): takes the laser distance readings (in metres) and returns a new, slightly
    changed copy. It adds a little random noise to each reading, sometimes replaces a
    reading with the maximum range (as if the beam saw nothing), and keeps every
    result within the sensor's minimum and maximum range.

    If augmentation is switched off in the configuration, both functions return
    unchanged copies.
    """

    def __init__(self, cfg: AugmentationConfig, max_range: float, min_range: float = 0.05,
                 seed: int = 0) -> None:
        self.cfg = cfg
        self.max_range, self.min_range = float(max_range), float(min_range)
        if (not torch.isfinite(torch.tensor([self.min_range, self.max_range])).all()
                or self.min_range <= 0 or self.max_range <= self.min_range):
            raise ValueError("LiDAR ranges must be finite with 0 < min_range < max_range")
        if cfg.image_shift < 0 or cfg.brightness < 0 or cfg.contrast < 0 or cfg.saturation < 0:
            raise ValueError("image augmentation strengths must be non-negative")
        if cfg.lidar_noise_std < 0 or not 0 <= cfg.lidar_dropout <= 1:
            raise ValueError("LiDAR noise must be non-negative and dropout must be in [0, 1]")
        self.generator = torch.Generator().manual_seed(int(seed))

    def _u(self, scale: float) -> float:
        return float((torch.rand((), generator=self.generator) * 2.0 - 1.0) * scale)

    def image(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 3 or x.shape[-3] != 3:
            raise ValueError(f"image must have shape (..., 3, H, W), got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise ValueError("image augmentation expects floating-point values in [0, 1]")
        if not torch.all(torch.isfinite(x)) or torch.any(x < 0) or torch.any(x > 1):
            raise ValueError("image augmentation expects finite values in [0, 1]")

        out = x.clone()
        if not self.cfg.enabled:
            return out

        _, height, width = out.shape[-3:]
        shift = int(self.cfg.image_shift)
        if shift:
            dy = int(torch.randint(-shift, shift + 1, (), generator=self.generator).item())
            dx = int(torch.randint(-shift, shift + 1, (), generator=self.generator).item())
            padded = F.pad(out, (shift, shift, shift, shift), mode="replicate")
            top, left = shift + dy, shift + dx
            out = padded[..., top:top + height, left:left + width]

        brightness = 1.0 + self._u(float(self.cfg.brightness))
        contrast = 1.0 + self._u(float(self.cfg.contrast))
        saturation = 1.0 + self._u(float(self.cfg.saturation))
        out = out * brightness
        mean = out.mean(dim=(-3, -2, -1), keepdim=True)
        out = (out - mean) * contrast + mean
        red, green, blue = out.unbind(dim=-3)
        gray = (0.299 * red + 0.587 * green + 0.114 * blue).unsqueeze(-3)
        out = gray + (out - gray) * saturation
        return out.clamp(0.0, 1.0)

    def lidar(self, r: torch.Tensor) -> torch.Tensor:
        if r.ndim < 1:
            raise ValueError("LiDAR readings must have at least one dimension")
        out = r.clone()
        if not self.cfg.enabled:
            return out
        if not out.is_floating_point():
            out = out.to(torch.float32)
        if self.cfg.lidar_noise_std:
            noise = torch.randn(out.shape, generator=self.generator, dtype=torch.float32)
            out = out + noise.to(device=out.device, dtype=out.dtype) * (
                float(self.cfg.lidar_noise_std) * self.max_range)
        if self.cfg.lidar_dropout:
            dropout = torch.rand(out.shape, generator=self.generator) < float(self.cfg.lidar_dropout)
            out = torch.where(dropout.to(device=out.device), torch.full_like(out, self.max_range), out)
        return out.clamp(min=self.min_range, max=self.max_range)
