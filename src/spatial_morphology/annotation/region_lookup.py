"""Assign existing morphology objects to CCF regions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spatial_morphology.preprocessing.coordinates import ScaleTransform
from spatial_morphology.registration.transforms import GeometricTransform


def annotate_object_regions(
    objects: pd.DataFrame,
    *,
    scale_transform: ScaleTransform,
    hist_to_atlas: GeometricTransform,
    annotation_plane: np.ndarray,
    hemisphere_plane: np.ndarray | None = None,
    expected_hemisphere: str | None = None,
    region_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    required = {"x_px", "y_px"}
    if not required.issubset(objects.columns):
        raise ValueError("objects must contain x_px and y_px columns.")
    annotation = np.asarray(annotation_plane)
    if annotation.ndim != 2:
        raise ValueError("annotation_plane must be 2D.")

    full_points = objects[["x_px", "y_px"]].to_numpy(dtype=float)
    # Convert pixel centers to edge coordinates before resizing, then back.
    reg_points = scale_transform.fullres_to_registration(full_points + 0.5) - 0.5
    atlas_points = hist_to_atlas.apply(reg_points)
    atlas_x = np.rint(atlas_points[:, 0]).astype(int)
    atlas_y = np.rint(atlas_points[:, 1]).astype(int)

    in_bounds = (
        (atlas_x >= 0)
        & (atlas_x < annotation.shape[1])
        & (atlas_y >= 0)
        & (atlas_y < annotation.shape[0])
    )
    region_ids = np.zeros(len(objects), dtype=int)
    region_ids[in_bounds] = annotation[
        atlas_y[in_bounds], atlas_x[in_bounds]
    ].astype(int)

    result = objects.copy()
    result["registration_x_px"] = reg_points[:, 0]
    result["registration_y_px"] = reg_points[:, 1]
    result["atlas_x_px"] = atlas_points[:, 0]
    result["atlas_y_px"] = atlas_points[:, 1]
    result["atlas_coordinate_in_bounds"] = in_bounds
    result["atlas_region_id"] = region_ids
    result["atlas_region_assigned"] = in_bounds & (region_ids != 0)

    if hemisphere_plane is not None:
        hemi = np.asarray(hemisphere_plane)
        if hemi.shape != annotation.shape:
            raise ValueError(
                "hemisphere_plane shape must match annotation_plane."
            )
        hemi_id = np.zeros(len(objects), dtype=int)
        hemi_id[in_bounds] = hemi[atlas_y[in_bounds], atlas_x[in_bounds]].astype(
            int
        )
        result["atlas_hemisphere_id"] = hemi_id
        if expected_hemisphere is not None:
            expected = {"left": 1, "right": 2}[expected_hemisphere.lower()]
            result["hemisphere_consistent"] = in_bounds & (hemi_id == expected)

    if region_table is not None:
        lookup = region_table.copy()
        if "atlas_region_id" not in lookup.columns:
            if "id" in lookup.columns:
                lookup = lookup.rename(columns={"id": "atlas_region_id"})
            else:
                raise ValueError(
                    "region_table must contain atlas_region_id or id."
                )
        result = result.merge(
            lookup, on="atlas_region_id", how="left", validate="many_to_one"
        )

    return result
