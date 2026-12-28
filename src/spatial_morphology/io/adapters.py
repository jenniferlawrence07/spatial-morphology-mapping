"""Convert one section of existing cell measurements to full image pixels."""

import pandas as pd

from .objects import validate_object_table


def read_cells(row):
    # Keep identifiers such as 003 intact and preserve the original fields.
    data = pd.read_csv(row.object_file, dtype=str, keep_default_na=False)
    if row.frame != "full_image_px":
        raise ValueError(
            "Confirm pixel units, origin, crop and image identity first."
        )
    if row.mode_name == "halo":
        if set(data) & {"object_id", "x_px", "y_px", "slide_id"}:
            raise ValueError("Choose points for already standardized data.")
        if set(data["Image Location"]) != {row.halo_image} or not row.halo_image:
            raise ValueError("Expected exactly the specified HALO image.")
        data["object_id"] = data["Object Id"]
        data["slide_id"] = row.slide_id
        for axis in "XY":
            low = pd.to_numeric(data[axis + "Min"])
            high = pd.to_numeric(data[axis + "Max"])
            if (low > high).any():
                raise ValueError("Reversed bounding box.")
            data[axis.lower() + "_px"] = (low + high) / 2
        method = "bbox_midpoint"
    elif row.mode_name == "points":
        method = "supplied_point"
    elif row.mode_name == "manual":
        coords = pd.read_csv(
            row.coordinate_file, dtype=str, keep_default_na=False
        )
        keys = ["slide_id", "object_id"]
        if set(data) & {"x_px", "y_px", "_merge"}:
            raise ValueError("Ambiguous manual join.")
        data = data.merge(
            coords[keys + ["x_px", "y_px"]],
            on=keys,
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        if not data.pop("_merge").eq("both").all():
            raise ValueError("Unmatched cell IDs.")
        method = "manual_match"
    else:
        raise ValueError("Choose halo, points or manual.")
    data = validate_object_table(data)
    if data.empty or set(data.slide_id) != {row.slide_id}:
        raise ValueError("Empty or mismatched slide.")
    if (
        data.object_id.duplicated().any()
        or data.object_id.str.strip().eq("").any()
    ):
        raise ValueError("Provide unique object IDs per section.")
    for key in ("sample_id", "mouse_id", "section_id", "hemisphere"):
        if key in data and not data[key].eq(row[key]).all():
            raise ValueError(f"Conflicting {key}")
        data[key] = row[key]
    if any(
        c.startswith(("atlas_", "registration_", "qc_", "hemisphere_consistent"))
        for c in data
    ):
        raise ValueError("Rename reserved columns first.")
    data["qc_coordinate_method"] = method
    return data
