
"""Registration-image downsampling with explicit coordinate bookkeeping."""

from __future__ import annotations

import numpy as np
from skimage.transform import resize

from .coordinates import ScaleTransform


def calculate_output_shape(
    height: int,
    width: int,
    max_dimension: int,
) -> tuple[int, int]:
    if min(height, width, max_dimension) <= 0:
        raise ValueError("height, width, and max_dimension must be positive.")
    largest = max(height, width)
    if largest <= max_dimension:
        return height, width
    scale = max_dimension / largest
    out_h = max(1, int(round(height * scale)))
    out_w = max(1, int(round(width * scale)))
    return out_h, out_w


def downsample_image(
    image: np.ndarray,
    *,
    max_dimension: int,
) -> tuple[np.ndarray, ScaleTransform]:
    """Downsample a 2D image and return the exact full->registration transform."""
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D image, received shape {array.shape}.")

    full_h, full_w = array.shape
    out_h, out_w = calculate_output_shape(full_h, full_w, max_dimension)
    transform = ScaleTransform(
        full_width=full_w,
        full_height=full_h,
        registration_width=out_w,
        registration_height=out_h,
    )

    if (out_h, out_w) == (full_h, full_w):
        return array.copy(), transform

    output = resize(
        array,
        (out_h, out_w),
        preserve_range=True,
        anti_aliasing=True,
    )
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        output = np.rint(np.clip(output, info.min, info.max)).astype(array.dtype)
    else:
        output = output.astype(array.dtype, copy=False)
    return output, transform
