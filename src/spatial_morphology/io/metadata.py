"""Sample metadata loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from spatial_morphology.preprocessing.orientation import (
    validate_hemisphere,
)


REQUIRED_COLUMNS = {
    "sample_id",
    "mouse_id",
    "slide_id",
    "hemisphere",
    "image_file",
}


def load_sample_metadata(
    path: str | Path,
) -> pd.DataFrame:
    """Load and validate sample metadata from CSV."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Sample metadata file not found: {path}"
        )

    data = pd.read_csv(
        path,
        dtype={
            "sample_id": str,
            "mouse_id": str,
            "slide_id": str,
        },
    )

    return validate_sample_metadata(data)


def validate_sample_metadata(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Validate required sample metadata fields."""
    missing = sorted(
        REQUIRED_COLUMNS.difference(data.columns)
    )

    if missing:
        raise ValueError(
            "Sample metadata is missing required "
            f"columns: {missing}"
        )

    result = data.copy()

    for column in [
        "sample_id",
        "mouse_id",
        "slide_id",
        "image_file",
    ]:
        if result[column].isna().any():
            raise ValueError(
                f"Metadata column {column!r} "
                "contains missing values."
            )

        if (
            result[column]
            .astype(str)
            .str.strip()
            .eq("")
            .any()
        ):
            raise ValueError(
                f"Metadata column {column!r} "
                "contains blank values."
            )

    if result["sample_id"].duplicated().any():
        duplicates = result.loc[
            result["sample_id"].duplicated(),
            "sample_id",
        ].tolist()

        raise ValueError(
            "sample_id values must be unique; "
            f"duplicates: {duplicates}"
        )

    result["hemisphere"] = (
        result["hemisphere"]
        .map(validate_hemisphere)
    )

    if "pixel_size_um" in result.columns:
        numeric = pd.to_numeric(
            result["pixel_size_um"],
            errors="coerce",
        )

        invalid = (
            result["pixel_size_um"].notna()
            & numeric.isna()
        )

        if invalid.any():
            raise ValueError(
                "pixel_size_um must be numeric when provided."
            )

        result["pixel_size_um"] = numeric

    return result


def get_sample_record(
    data: pd.DataFrame,
    sample_id: str,
) -> pd.Series:
    """Return exactly one sample metadata record."""
    matches = data.loc[
        data["sample_id"] == str(sample_id)
    ]

    if len(matches) != 1:
        raise KeyError(
            "Expected exactly one metadata row for "
            f"sample_id={sample_id!r}."
        )

    return matches.iloc[0]
