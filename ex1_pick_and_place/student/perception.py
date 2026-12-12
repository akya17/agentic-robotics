"""T1.2 - RGB perception: find coloured cubes in an RGB image.

Use only NumPy and SciPy to implement the solution, without relying on the
depth image.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage


@dataclass
class Detection:
    color: str
    mask: np.ndarray  # (H, W) bool, pixels belonging to this cube
    centroid_px: tuple[float, float]  # (u, v) of the mask centroid
    area_px: int


def detect_cubes(rgb: np.ndarray, colors: list[str]) -> list[Detection]:
    """Segment each requested material colour in HSV, then split into connected blobs."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3 or image.size == 0:
        return []

    image = image[..., :3].astype(np.float32)
    if float(np.nanmax(image)) > 1.5:
        image /= 255.0
    image = np.clip(np.nan_to_num(image), 0.0, 1.0)

    # Vectorized RGB -> HSV
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    hi = np.maximum(np.maximum(r, g), b)
    lo = np.minimum(np.minimum(r, g), b)
    delta = hi - lo

    hue = np.zeros_like(hi)
    chromatic = delta > 1e-6

    is_r = chromatic & (hi == r)
    is_g = chromatic & (hi == g)
    is_b = chromatic & (hi == b)

    # Correct 60-degree scale and offsets (120 for G, 240 for B)
    hue[is_r] = (60.0 * ((g[is_r] - b[is_r]) / delta[is_r])) % 360.0
    hue[is_g] = (60.0 * ((b[is_g] - r[is_g]) / delta[is_g]) + 120.0) % 360.0
    hue[is_b] = (60.0 * ((r[is_b] - g[is_b]) / delta[is_b]) + 240.0) % 360.0

    saturation = np.divide(delta, hi, out=np.zeros_like(delta), where=hi > 1e-6)

    # Calibrated hue thresholds
    hue_ranges = {
        "red": ((0.0, 14.0), (346.0, 360.0)),
        "orange": ((14.0, 42.0),),
        "yellow": ((42.0, 76.0),),
        "green": ((76.0, 170.0),),
        "blue": ((190.0, 260.0),),
        "purple": ((260.0, 346.0),),
    }

    # Filter out dull table background and extreme dark/bright noise
    valid_color = np.isfinite(image).all(axis=2) & (saturation >= 0.25) & (hi >= 0.12)
    structure = np.ones((3, 3), dtype=bool)
    min_area = max(8, int(image.shape[0] * image.shape[1] * 0.00005))

    detections: list[Detection] = []

    for color in dict.fromkeys(colors):
        ranges = hue_ranges.get(color)
        if ranges is None:
            continue

        in_hue = np.zeros(hue.shape, dtype=bool)
        for low, high in ranges:
            in_hue |= (hue >= low) & (hue <= high)

        binary = valid_color & in_hue
        binary = ndimage.binary_closing(binary, structure=structure)

        labels, count = ndimage.label(binary)
        if count == 0:
            continue

        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        for label_id in range(1, count + 1):
            area = int(sizes[label_id])
            if area < min_area:
                continue

            mask = (labels == label_id)
            rows, cols = np.nonzero(mask)
            if rows.size == 0:
                continue

            detections.append(
                Detection(
                    color=color,
                    mask=mask,
                    centroid_px=(float(cols.mean()), float(rows.mean())),
                    area_px=area,
                )
            )

    return detections