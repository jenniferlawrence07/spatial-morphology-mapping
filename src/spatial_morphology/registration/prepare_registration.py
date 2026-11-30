
"""Prepare DAPI/reference images for atlas registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spatial_morphology.io.images import (
    choose_tiff_level,
    inspect_tiff,
    load_tiff_plane,
    load_vsi_full_plane,
    load_vsi_preview,
)
from spatial_morphology.preprocessing.coordinates import ScaleTransform
from spatial_morphology.preprocessing.downsample import downsample_image


@dataclass(frozen=True)
class RegistrationInput:
    image: np.ndarray
    scale_transform: ScaleTransform | None
    source_path: str
    preview_only: bool
    coordinate_mapping_supported: bool
    source_level: int | None


def prepare_registration_input(
    image_path: str | Path,
    *,
    max_dimension: int,
    channel_index: int | None = 0,
    allow_vsi_preview: bool = False,
    prefer_direct_vsi: bool = True,
) -> RegistrationInput:
    path = Path(image_path)
    suffix = path.suffix.lower()

    if suffix == ".vsi":
        if prefer_direct_vsi:
            try:
                loaded = load_vsi_full_plane(path, channel_index=channel_index or 0)
            except (FileNotFoundError, ImportError):
                if not allow_vsi_preview:
                    raise
                loaded = load_vsi_preview(path)
        else:
            if not allow_vsi_preview:
                raise ValueError("VSI preview use is disabled.")
            loaded = load_vsi_preview(path)

        image, local_transform = downsample_image(
            loaded.array,
            max_dimension=max_dimension,
        )
        if loaded.coordinate_mapping_supported:
            return RegistrationInput(
                image=image,
                scale_transform=local_transform,
                source_path=str(path),
                preview_only=False,
                coordinate_mapping_supported=True,
                source_level=0,
            )
        return RegistrationInput(
            image=image,
            scale_transform=None,
            source_path=str(path),
            preview_only=True,
            coordinate_mapping_supported=False,
            source_level=None,
        )

    report = inspect_tiff(path)
    full = report["levels"][0]
    level_index = choose_tiff_level(path, max_dimension=max_dimension)
    loaded = load_tiff_plane(
        path,
        level_index=level_index,
        channel_index=channel_index,
    )
    image = loaded.array
    if max(image.shape) > max_dimension:
        image, _ = downsample_image(image, max_dimension=max_dimension)

    transform = ScaleTransform(
        full_width=int(full["width"]),
        full_height=int(full["height"]),
        registration_width=int(image.shape[1]),
        registration_height=int(image.shape[0]),
    )
    return RegistrationInput(
        image=image,
        scale_transform=transform,
        source_path=str(path),
        preview_only=False,
        coordinate_mapping_supported=True,
        source_level=level_index,
    )
