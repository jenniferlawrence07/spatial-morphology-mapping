"""Warp atlas planes into histology registration-image space."""

from __future__ import annotations

import numpy as np
from skimage.transform import ProjectiveTransform, warp

from .transforms import GeometricTransform


def warp_atlas_to_histology(
    atlas_image: np.ndarray,
    *,
    hist_to_atlas: GeometricTransform,
    output_shape: tuple[int, int],
    labels: bool = False,
) -> np.ndarray:
    """Resample an atlas plane into histology space.

    ``hist_to_atlas`` maps output (histology) x,y coordinates to input (atlas)
    x,y coordinates, which is exactly the inverse-map convention required by
    ``skimage.transform.warp``.
    """
    inverse_map = ProjectiveTransform(matrix=hist_to_atlas.params)
    order = 0 if labels else 1
    result = warp(
        np.asarray(atlas_image),
        inverse_map=inverse_map,
        output_shape=output_shape,
        order=order,
        preserve_range=True,
        mode="constant",
        cval=0,
    )
    if labels:
        return np.rint(result).astype(atlas_image.dtype)
    return result.astype(atlas_image.dtype, copy=False)


def label_boundaries(label_image: np.ndarray) -> np.ndarray:
    labels = np.asarray(label_image)
    if labels.ndim != 2:
        raise ValueError("label_image must be 2D.")
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    return boundary
