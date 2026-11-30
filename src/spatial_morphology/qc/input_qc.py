"""Input-level quality control.

This module checks whether files and coordinates are internally valid.
It does not make biological inclusion/exclusion decisions.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from spatial_morphology.preprocessing.coordinates import (
    validate_coordinates_in_bounds,
)


def object_coordinate_qc(
    objects: pd.DataFrame,
    *,
    width: int,
    height: int,
) -> dict:
    """Summarize whether object coordinates fall within image bounds.

    Parameters
    ----------
    objects
        Object table containing ``x_px`` and ``y_px`` columns.
    width
        Image width in pixels.
    height
        Image height in pixels.

    Returns
    -------
    dict
        Structured QC summary.
    """
    required = {"x_px", "y_px"}

    missing = required.difference(objects.columns)

    if missing:
        raise ValueError(
            "Object table is missing required coordinate "
            f"columns: {sorted(missing)}"
        )

    points = objects[
        ["x_px", "y_px"]
    ].to_numpy(dtype=float)

    valid = validate_coordinates_in_bounds(
        points,
        width=width,
        height=height,
    )

    return {
        "object_count": int(len(objects)),
        "coordinates_in_bounds": int(valid.sum()),
        "coordinates_out_of_bounds": int((~valid).sum()),
        "all_coordinates_valid": bool(valid.all()),
    }


def file_qc(
    paths: dict[
        str,
        str | Path | None,
    ],
) -> dict:
    """Report whether provided input paths exist."""
    result = {}

    for name, value in paths.items():
        if value is None or str(value).strip() == "":
            result[name] = {
                "provided": False,
                "exists": False,
            }
            continue

        path = Path(value)

        result[name] = {
            "provided": True,
            "exists": path.exists(),
            "path": str(path),
        }

    return result
