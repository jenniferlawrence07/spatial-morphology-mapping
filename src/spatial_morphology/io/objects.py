"""Generic morphology/object-table I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_OBJECT_COLUMNS = {
    "object_id",
    "slide_id",
    "x_px",
    "y_px",
}


def load_objects(
    path: str | Path,
) -> pd.DataFrame:
    """Load and validate a morphology object table."""
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(
            f"Object table not found: {p}"
        )

    data = pd.read_csv(p)

    return validate_object_table(data)


def validate_object_table(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Validate required object identifiers and coordinates.

    Extra morphology columns are intentionally preserved.
    """
    missing = sorted(
        REQUIRED_OBJECT_COLUMNS.difference(
            data.columns
        )
    )

    if missing:
        raise ValueError(
            "Object table is missing required "
            f"columns: {missing}"
        )

    result = data.copy()

    if result["object_id"].isna().any():
        raise ValueError(
            "object_id contains missing values."
        )

    if result["slide_id"].isna().any():
        raise ValueError(
            "slide_id contains missing values."
        )

    for column in ["x_px", "y_px"]:
        converted = pd.to_numeric(
            result[column],
            errors="coerce",
        )

        if converted.isna().any():
            raise ValueError(
                f"{column} must contain only numeric coordinates."
            )

        if not np.isfinite(
            converted.to_numpy()
        ).all():
            raise ValueError(
                f"{column} must contain only finite coordinates."
            )

        result[column] = converted.astype(float)

    return result
