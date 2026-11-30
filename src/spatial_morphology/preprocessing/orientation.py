
"""Explicit hemisphere/orientation helpers.

No orientation change is applied automatically. Any flip must be intentional and recorded.
"""

from __future__ import annotations

import numpy as np

VALID_HEMISPHERES = {"left", "right"}


def validate_hemisphere(value: str) -> str:
    hemi = str(value).strip().lower()
    if hemi not in VALID_HEMISPHERES:
        raise ValueError("hemisphere must be exactly 'left' or 'right'.")
    return hemi


def mirror_image_horizontal(image: np.ndarray) -> np.ndarray:
    if image.ndim < 2:
        raise ValueError("Image must have at least two dimensions.")
    return np.flip(image, axis=-1).copy()


def mirror_points_horizontal(points_xy: np.ndarray, width: int) -> np.ndarray:
    if width <= 0:
        raise ValueError("width must be positive.")
    points = np.asarray(points_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must have shape (N, 2).")
    result = points.copy()
    result[:, 0] = (width - 1) - result[:, 0]
    return result
