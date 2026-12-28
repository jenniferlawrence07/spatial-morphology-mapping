"""ROI-level tissue-integrity calculations.

This module intentionally does not detect cracks/folds automatically. It accepts a
binary damage mask that has been created/validated by a separate process and measures
its overlap with CCF-derived regions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_region_damage(
    region_labels_histology: np.ndarray,
    damage_mask: np.ndarray,
    *,
    region_ids: list[int] | None = None,
) -> pd.DataFrame:
    labels = np.asarray(region_labels_histology)
    damage = np.asarray(damage_mask).astype(bool)
    if labels.ndim != 2 or damage.ndim != 2 or labels.shape != damage.shape:
        raise ValueError(
            "region label image and damage mask must be same-shape 2D arrays."
        )
    ids = (
        region_ids
        if region_ids is not None
        else [int(v) for v in np.unique(labels) if v != 0]
    )
    rows = []
    for region_id in ids:
        region = labels == int(region_id)
        area = int(region.sum())
        damaged = int((region & damage).sum())
        fraction = float(damaged / area) if area else float("nan")
        rows.append(
            {
                "atlas_region_id": int(region_id),
                "roi_area_px": area,
                "damaged_area_px": damaged,
                "damage_fraction": fraction,
            }
        )
    return pd.DataFrame(rows)


def classify_damage_fraction(
    fraction: float,
    *,
    pass_max: float | None,
    warn_max: float | None,
) -> str:
    if pass_max is None or warn_max is None:
        return "NOT_EVALUATED"
    if not 0 <= pass_max <= warn_max <= 1:
        raise ValueError("Require 0 <= pass_max <= warn_max <= 1.")
    if not np.isfinite(fraction):
        return "FAIL"
    if fraction <= pass_max:
        return "PASS"
    if fraction <= warn_max:
        return "WARN"
    return "FAIL"
