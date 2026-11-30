"""Microscopy image I/O.

Core production input is TIFF/OME-TIFF. Olympus/Evident VSI is supported in two
ways:
1. inspection and embedded-preview extraction with tifffile; and
2. optional direct full-pixel reading through bioio-vsi when the complete
   VSI + companion ETS directory is present.

A preview-only VSI must never be used to map full-resolution morphology
coordinates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from spatial_morphology.preprocessing.channels import select_channel


@dataclass(frozen=True)
class LoadedImage:
    """Image array together with spatial and provenance metadata."""

    array: np.ndarray
    path: str
    axes: str
    width: int
    height: int
    dtype: str
    preview_only: bool
    coordinate_mapping_supported: bool
    pixel_size_x_um: float | None = None
    pixel_size_y_um: float | None = None
    channel_names: tuple[str, ...] = ()

    def metadata(self) -> dict[str, Any]:
        """Return metadata without the potentially large image array."""
        data = asdict(self)
        data.pop("array", None)
        return data


def _require_file(path: str | Path) -> Path:
    """Validate that path exists and refers to a file."""
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")

    if not p.is_file():
        raise ValueError(f"Expected a file, received: {p}")

    return p


def _spatial_shape(
    shape: tuple[int, ...],
    axes: str,
) -> tuple[int, int]:
    """Return image height and width from TIFF axis metadata."""
    axes = axes.upper()

    if "Y" not in axes or "X" not in axes:
        raise ValueError(
            f"Image axes must contain Y and X; received {axes!r}."
        )

    return (
        int(shape[axes.index("Y")]),
        int(shape[axes.index("X")]),
    )


def inspect_tiff(
    path: str | Path,
    series_index: int = 0,
) -> dict[str, Any]:
    """Inspect TIFF/OME-TIFF series and pyramid levels."""
    p = _require_file(path)

    with tifffile.TiffFile(p) as tf:
        if not 0 <= series_index < len(tf.series):
            raise IndexError(
                "series_index is outside available TIFF series."
            )

        series = tf.series[series_index]
        levels = []

        for i, level in enumerate(series.levels):
            axes = level.axes
            height, width = _spatial_shape(
                level.shape,
                axes,
            )

            levels.append(
                {
                    "level": i,
                    "shape": tuple(
                        int(value)
                        for value in level.shape
                    ),
                    "axes": axes,
                    "height": height,
                    "width": width,
                    "dtype": str(level.dtype),
                }
            )

    return {
        "path": str(p),
        "series_index": series_index,
        "levels": levels,
    }


def choose_tiff_level(
    path: str | Path,
    *,
    max_dimension: int,
    series_index: int = 0,
) -> int:
    """Choose an appropriate TIFF pyramid level for registration.

    The highest-resolution level that does not exceed max_dimension is
    preferred. If every level is larger, the smallest available level is
    returned and may subsequently be downsampled further.
    """
    report = inspect_tiff(
        path,
        series_index=series_index,
    )

    levels = report["levels"]

    acceptable = [
        item
        for item in levels
        if max(
            item["height"],
            item["width"],
        )
        <= max_dimension
    ]

    if acceptable:
        return min(
            acceptable,
            key=lambda item: item["level"],
        )["level"]

    return levels[-1]["level"]


def load_tiff_plane(
    path: str | Path,
    *,
    series_index: int = 0,
    level_index: int = 0,
    channel_index: int | None = None,
) -> LoadedImage:
    """Load one 2D channel from TIFF or OME-TIFF."""
    p = _require_file(path)

    with tifffile.TiffFile(p) as tf:
        if not 0 <= series_index < len(tf.series):
            raise IndexError(
                "series_index is outside available TIFF series."
            )

        series = tf.series[series_index]

        if not 0 <= level_index < len(series.levels):
            raise IndexError(
                "level_index is outside available pyramid levels."
            )

        level = series.levels[level_index]

        axes = level.axes
        array = level.asarray()

    plane = select_channel(
        array,
        axes=axes,
        channel_index=channel_index,
    )

    return LoadedImage(
        array=plane,
        path=str(p),
        axes="YX",
        width=int(plane.shape[1]),
        height=int(plane.shape[0]),
        dtype=str(plane.dtype),
        preview_only=False,
        coordinate_mapping_supported=True,
    )


def vsi_companion_candidates(
    path: str | Path,
) -> list[Path]:
    """Return common locations for VSI companion ETS directories."""
    p = Path(path)
    stem = p.stem

    return [
        p.parent / f"_{stem}_",
        p.parent / f"_{stem}",
        p.parent / stem,
    ]


def find_vsi_companion_dir(
    path: str | Path,
) -> Path | None:
    """Locate the companion directory containing VSI ETS pixel data."""
    for candidate in vsi_companion_candidates(path):
        if (
            candidate.is_dir()
            and any(candidate.rglob("*.ets"))
        ):
            return candidate

    return None


def inspect_vsi_container(
    path: str | Path,
) -> dict[str, Any]:
    """Inspect readable content contained directly inside a VSI file."""
    p = _require_file(path)

    pages: list[dict[str, Any]] = []

    with tifffile.TiffFile(p) as tf:
        for i, page in enumerate(tf.pages):
            sis = page.tags.get("OlympusSIS")
            sis_value = (
                sis.value
                if sis is not None
                else None
            )

            pages.append(
                {
                    "page": i,
                    "shape": tuple(
                        int(value)
                        for value in page.shape
                    ),
                    "dtype": str(page.dtype),
                    "compression": str(page.compression),
                    "olympus_sis": sis_value,
                }
            )

    companion = find_vsi_companion_dir(p)

    return {
        "path": str(p),
        "file_size_bytes": p.stat().st_size,
        "companion_ets_dir": (
            str(companion)
            if companion
            else None
        ),
        "full_pixel_data_available": companion is not None,
        "pages": pages,
    }


def load_vsi_preview(
    path: str | Path,
) -> LoadedImage:
    """Load the largest readable embedded 2D VSI preview.

    Preview images are useful for prototype registration but cannot be used
    for rigorous mapping of full-resolution morphology coordinates.
    """
    p = _require_file(path)

    candidates: list[
        tuple[int, np.ndarray]
    ] = []

    with tifffile.TiffFile(p) as tf:
        for i, page in enumerate(tf.pages):
            if len(page.shape) != 2:
                continue

            try:
                array = page.asarray()
            except Exception:
                continue

            candidates.append(
                (i, array)
            )

    if not candidates:
        raise RuntimeError(
            "No readable embedded 2D VSI preview was found. "
            "The full VSI/ETS dataset or a lossless OME-TIFF "
            "export is required."
        )

    _, plane = max(
        candidates,
        key=lambda item: (
            item[1].shape[0]
            * item[1].shape[1]
        ),
    )

    return LoadedImage(
        array=plane,
        path=str(p),
        axes="YX",
        width=int(plane.shape[1]),
        height=int(plane.shape[0]),
        dtype=str(plane.dtype),
        preview_only=True,
        coordinate_mapping_supported=False,
    )


def load_vsi_full_plane(
    path: str | Path,
    *,
    channel_index: int = 0,
    t: int = 0,
    z: int = 0,
) -> LoadedImage:
    """Load full VSI pixels through optional BioIO dependencies."""
    p = _require_file(path)

    companion = find_vsi_companion_dir(p)

    if companion is None:
        raise FileNotFoundError(
            "VSI companion ETS directory was not found. "
            "A complete cellSens/VS dataset requires the "
            ".vsi plus its sibling _<name>_/.../*.ets files."
        )

    try:
        from bioio import BioImage
        import bioio_vsi  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Direct VSI reading requires optional dependencies. "
            "Run: pip install '.[vsi]'"
        ) from exc

    image = BioImage(str(p))

    plane = image.get_image_data(
        "YX",
        T=t,
        C=channel_index,
        Z=z,
    )

    physical_sizes = image.physical_pixel_sizes

    names = tuple(
        str(name)
        for name in (
            image.channel_names or ()
        )
    )

    return LoadedImage(
        array=np.asarray(plane),
        path=str(p),
        axes="YX",
        width=int(plane.shape[1]),
        height=int(plane.shape[0]),
        dtype=str(plane.dtype),
        preview_only=False,
        coordinate_mapping_supported=True,
        pixel_size_x_um=(
            float(physical_sizes.X)
            if physical_sizes.X is not None
            else None
        ),
        pixel_size_y_um=(
            float(physical_sizes.Y)
            if physical_sizes.Y is not None
            else None
        ),
        channel_names=names,
    )
