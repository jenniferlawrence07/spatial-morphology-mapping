"""Run a single coronal hemisection. All labels remain candidates for review."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tif
from matplotlib import pyplot as plt
from scipy.ndimage import distance_transform_edt

from .annotation.region_lookup import annotate_object_regions
from .io.adapters import read_cells
from .io.metadata import validate_sample_metadata
from .io.outputs import load_json, save_json
from .preprocessing.coordinates import (
    ScaleTransform,
    validate_coordinates_in_bounds,
)
from .qc.registration_qc import object_mapping_metrics
from .qc.roi_qc import calculate_region_damage
from .registration.fit import fit_section
from .registration.prepare_registration import prepare_registration_input
from .registration.warp import label_boundaries, warp_atlas_to_histology


def samples(path):
    table = validate_sample_metadata(
        pd.read_csv(path, dtype=str, keep_default_na=False)
    )
    for key in table.sample_id:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Unsafe sample_id.")
    return table.set_index("sample_id", drop=False)


def prepare(row, folder):
    # The quantitative runner accepts exported TIFFs only.
    if Path(row.image_file).suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Export the full DAPI hemisection as TIFF.")
    result = prepare_registration_input(
        row.image_file,
        max_dimension=int(row.max_dim),
        channel_index=int(row.dapi_channel_index),
    )
    if result.preview_only or not result.coordinate_mapping_supported:
        raise ValueError("Cannot use a preview.")
    folder.mkdir(parents=True, exist_ok=True)
    tif.imwrite(folder / "registration_image.tif", result.image)
    save_json(
        dict(
            scale=result.scale_transform.to_dict(),
            source=result.source_path,
            level=result.source_level,
            channel=row.dapi_channel_index,
            sample=row.sample_id,
            max_dim=row.max_dim,
        ),
        folder / "scale.json",
    )


def damage_report(labels, path):
    # An unreviewed section has unknown damage, even if no cracks are obvious.
    if path:
        mask = tif.imread(path)
        if mask.shape != labels.shape or not np.isin(mask, [0, 1, 255]).all():
            raise ValueError(
                "Damage mask must use the registration grid and binary values."
            )
        return calculate_region_damage(labels, mask), mask > 0
    ids = np.unique(labels)
    return pd.DataFrame(
        {"atlas_region_id": ids[ids > 0], "damage_fraction": np.nan}
    ), None


def overlay(image, labels, cells, mask, path):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image, cmap="gray", vmax=np.percentile(image, 99.9))
    yy, xx = np.nonzero(label_boundaries(labels))
    ax.scatter(xx, yy, s=0.15, color="cyan", linewidths=0)
    if mask is not None:
        ax.imshow(
            np.ma.masked_where(~mask, mask),
            cmap="Reds",
            vmin=0,
            vmax=1,
            alpha=0.5,
        )
    ax.scatter(cells.registration_x_px, cells.registration_y_px, s=4, c="gold")
    ax.set_title(
        "DAPI   /   cyan CCF borders   /   gold objects   /   red marked damage"
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def annotate(row, folder):
    scale_info = load_json(folder / "scale.json")
    scale = ScaleTransform.from_dict(scale_info["scale"])
    image = tif.imread(folder / "registration_image.tif")
    if (
        scale_info["source"],
        scale_info["sample"],
        scale_info["max_dim"],
        scale_info["channel"],
    ) != (
        row.image_file,
        row.sample_id,
        row.max_dim,
        row.dapi_channel_index,
    ) or image.shape != (scale.registration_height, scale.registration_width):
        raise ValueError("Stale preparation. Regenerate DAPI and landmarks.")
    cache = Path(row.atlas_dir)
    meta = load_json(cache / "atlas.json")
    if (meta["ap_index"], meta["atlas_version"], meta["atlas_name"]) != (
        int(row.atlas_ap_index),
        row.atlas_version,
        row.atlas_name,
    ):
        raise ValueError("Wrong atlas, release or AP plane.")
    spacing = float(meta["resolution_um"][0])
    labels = tif.imread(cache / "labels.tif")
    sides = tif.imread(cache / "sides.tif")
    lookup = pd.read_csv(cache / "regions.csv", keep_default_na=False).rename(
        columns={
            "id": "atlas_region_id",
            "name": "atlas_region_name",
            "acronym": "atlas_acronym",
        }
    )
    if (
        sides.shape != labels.shape
        or labels.ndim != 2
        or not np.issubdtype(labels.dtype, np.integer)
    ):
        raise ValueError("Invalid atlas planes.")
    if set(np.unique(labels)) - {0} - set(lookup.atlas_region_id):
        raise ValueError("Unknown atlas IDs.")
    side = {"left": 1, "right": 2}[row.hemisphere]
    transform, pairs, qc = fit_section(
        row.landmark_file, image.shape, sides, side, spacing, row.reflection
    )
    # Restrict the ROI denominator to the recorded anatomical side.
    half = np.where(sides == side, labels, 0)
    regions = warp_atlas_to_histology(
        half, hist_to_atlas=transform, output_shape=image.shape, labels=True
    )
    if not regions.any():
        raise ValueError("No atlas tissue overlaps this grid.")
    roi, mask = damage_report(regions, row.damage_file)
    objects = read_cells(row)
    xy = objects[["x_px", "y_px"]].to_numpy()
    inside = validate_coordinates_in_bounds(
        xy, width=scale.full_width, height=scale.full_height
    )
    if not inside.all():
        raise ValueError(
            f"{sum(~inside)} objects outside DAPI. Check crop and units."
        )
    cells = annotate_object_regions(
        objects,
        scale_transform=scale,
        hist_to_atlas=transform,
        annotation_plane=labels,
        hemisphere_plane=sides,
        expected_hemisphere=row.hemisphere,
        region_table=lookup,
    )
    # Hide no rows. A candidate across the midline is never eligible.
    cells["atlas_region_assigned"] &= cells.hemisphere_consistent
    cells["atlas_ap_index"] = meta["ap_index"]
    cells["atlas_name"] = meta["atlas_name"]
    cells["atlas_version"] = meta["atlas_version"]
    cells["atlas_resolution_um"] = spacing
    cells["qc_roi_damage_fraction"] = cells.atlas_region_id.map(
        roi.set_index("atlas_region_id").damage_fraction
    )
    x, y = (
        np.rint(cells[["registration_x_px", "registration_y_px"]].to_numpy())
        .astype(int)
        .T
    )
    x = x.clip(0, image.shape[1] - 1)
    y = y.clip(0, image.shape[0] - 1)
    cells["qc_damage_here"] = pd.NA if mask is None else mask[y, x]
    cells["qc_grid_agrees"] = regions[y, x] == cells.atlas_region_id
    dist = distance_transform_edt(~label_boundaries(half)) * spacing
    ax, ay = np.rint(cells[["atlas_x_px", "atlas_y_px"]].to_numpy()).astype(int).T
    valid = cells.atlas_region_assigned.to_numpy()
    distance = np.full(len(cells), np.nan)
    distance[valid] = dist[ay[valid], ax[valid]]
    cells["qc_boundary_um"] = distance
    cells["qc_near_boundary"] = valid & (
        distance <= qc["held_out"]["max_landmark_error_um"] + spacing
    )
    cells["qc_status"] = np.select(
        [
            ~valid,
            ~cells.qc_grid_agrees,
            cells.qc_damage_here.eq(True).fillna(False).astype(bool),
            cells.qc_near_boundary,
            cells.qc_roi_damage_fraction.isna(),
        ],
        [
            "unassigned",
            "grid_review",
            "damaged",
            "boundary_review",
            "damage_unknown",
        ],
        default="review",
    )
    qc["mapping"] = object_mapping_metrics(cells)
    qc["transform"] = transform.to_dict()
    qc["atlas"] = meta
    qc["sample"] = row.to_dict()
    pairs.to_csv(folder / "errors.csv", index=False)
    tif.imwrite(folder / "roi_labels.tif", regions)
    roi.merge(lookup, how="left", on="atlas_region_id").to_csv(
        folder / "roi_qc.csv", index=False
    )
    overlay(image, regions, cells, mask, folder / "overlay.png")
    save_json(qc, folder / "qc.json")
    cells.to_csv(folder / "cells.csv", index=False)
    return cells
