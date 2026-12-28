"""Landmark-table validation for histology-to-atlas registration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {"hist_x_px", "hist_y_px", "atlas_x_px", "atlas_y_px"}


def load_landmarks(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Landmark file not found: {p}")
    return validate_landmarks(pd.read_csv(p))


def validate_landmarks(data: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED.difference(data.columns))
    if missing:
        raise ValueError(f"Landmark table is missing required columns: {missing}")
    result = data.copy()
    if "enabled" in result.columns:
        enabled = result["enabled"]
        if enabled.dtype != bool:
            enabled = (
                enabled.astype(str)
                .str.strip()
                .str.lower()
                .map({"true": True, "false": False, "1": True, "0": False})
            )
            if enabled.isna().any():
                raise ValueError("enabled must contain boolean-like values.")
        result = result.loc[enabled].copy()
    for column in sorted(REQUIRED):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[list(REQUIRED)].isna().any().any():
        raise ValueError("Landmark coordinates must be numeric and non-missing.")
    if not np.isfinite(result[list(REQUIRED)].to_numpy(float)).all():
        raise ValueError("Landmark coordinates must be finite.")
    return result.reset_index(drop=True)


def landmark_arrays(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    hist = data[["hist_x_px", "hist_y_px"]].to_numpy(dtype=float)
    atlas = data[["atlas_x_px", "atlas_y_px"]].to_numpy(dtype=float)
    return hist, atlas
