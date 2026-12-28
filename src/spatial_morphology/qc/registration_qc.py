"""Registration-quality metrics.

Thresholds are deliberately optional; v0.1 reports measurements without inventing
PASS/FAIL criteria before validation against expert annotations.
"""

from __future__ import annotations

import numpy as np


def landmark_metrics(
    residuals_px: np.ndarray, *, atlas_resolution_um: float
) -> dict:
    residuals = np.asarray(residuals_px, dtype=float)
    if residuals.ndim != 1 or len(residuals) == 0:
        raise ValueError("residuals_px must be a non-empty 1D array.")
    um = residuals * float(atlas_resolution_um)
    return {
        "mean_landmark_error_px": float(np.mean(residuals)),
        "median_landmark_error_px": float(np.median(residuals)),
        "p95_landmark_error_px": float(np.percentile(residuals, 95)),
        "max_landmark_error_px": float(np.max(residuals)),
        "mean_landmark_error_um": float(np.mean(um)),
        "median_landmark_error_um": float(np.median(um)),
        "p95_landmark_error_um": float(np.percentile(um, 95)),
        "max_landmark_error_um": float(np.max(um)),
    }


def object_mapping_metrics(annotated_objects) -> dict:
    n = len(annotated_objects)
    if n == 0:
        return {"object_count": 0, "fraction_objects_in_atlas": float("nan")}
    assigned = annotated_objects["atlas_region_assigned"].astype(bool).to_numpy()
    result = {
        "object_count": int(n),
        "objects_with_region": int(assigned.sum()),
        "fraction_objects_in_atlas": float(assigned.mean()),
    }
    if "hemisphere_consistent" in annotated_objects.columns:
        valid = (
            annotated_objects["atlas_coordinate_in_bounds"]
            .astype(bool)
            .to_numpy()
        )
        if valid.any():
            result["fraction_hemisphere_consistent"] = float(
                annotated_objects.loc[valid, "hemisphere_consistent"]
                .astype(bool)
                .mean()
            )
    return result
