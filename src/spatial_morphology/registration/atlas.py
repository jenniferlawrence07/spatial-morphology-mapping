from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from brainglobe_atlasapi import BrainGlobeAtlas


ALLEN_CCF_NAME = "allen-adult-mouse-ccf-atlas"
REMOTE = "s3://allen-atlas-assets"
ALLEN_CCF_RESOLUTION_UM = 10


def load_allen_ccf(version: str | None = None) -> BrainGlobeAtlas:
    """Discover a pilot release or request the version recorded for the study."""
    from brainglobe_atlasapi import BrainGlobeAtlas

    return BrainGlobeAtlas(
        ALLEN_CCF_NAME,
        remote=REMOTE,
        resolution=ALLEN_CCF_RESOLUTION_UM,
        version=version,
        dask=True,
        check_latest=False,
    )


# Define coronal axis based on atlas orientation
def get_coronal_axis(orientation: str) -> int:
    """Return the atlas axis corresponding to anterior-posterior position."""
    orientation = orientation.lower()

    if len(orientation) != 3 or any(
        sum(c in pair for c in orientation) != 1 for pair in ("ap", "si", "lr")
    ):
        raise ValueError(f"Invalid atlas orientation: {orientation}")
    for axis, direction in enumerate(orientation):
        if direction in {"a", "p"}:
            return axis

    raise ValueError(
        "Atlas orientation does not contain an anterior-posterior axis: "
        f"{orientation!r}"
    )


# Extract 2D coronal plane from 3D atlas volume
def extract_coronal_plane(
    volume: Any,
    *,
    orientation: str,
    plane_index: int,
) -> np.ndarray:
    """Extract one 2D coronal plane from a 3D atlas volume."""
    array = volume

    if array.ndim != 3:
        raise ValueError(
            "Atlas volume must be three-dimensional; "
            f"received shape {array.shape}."
        )

    axis = get_coronal_axis(orientation)

    if not 0 <= plane_index < array.shape[axis]:
        raise IndexError(
            f"plane_index={plane_index} is outside axis "
            f"{axis} with size {array.shape[axis]}."
        )

    indices = [slice(None)] * 3
    indices[axis] = plane_index
    return np.asarray(array[tuple(indices)])


# Get coronal plane from Allen anatomical template
def get_template_plane(
    atlas: BrainGlobeAtlas,
    plane_index: int,
) -> np.ndarray:
    """Return one coronal plane from the Allen anatomical template."""
    return extract_coronal_plane(
        atlas.template,
        orientation=atlas.orientation,
        plane_index=plane_index,
    )


# Gives the coronal plane of Allen region IDs from the atlas
def get_annotation_plane(
    atlas: BrainGlobeAtlas,
    plane_index: int,
) -> np.ndarray:
    """Return the matching coronal plane of Allen region IDs."""
    return extract_coronal_plane(
        atlas.annotation,
        orientation=atlas.orientation,
        plane_index=plane_index,
    )


def lookup_structure(
    atlas: BrainGlobeAtlas,
    structure_id: int,
) -> dict[str, Any] | None:
    """Return Allen region information for one structure ID."""
    if int(structure_id) == 0:
        return None

    matches = atlas.lookup_df.loc[atlas.lookup_df["id"] == int(structure_id)]

    if matches.empty:
        raise KeyError(f"Allen structure ID {structure_id} was not found.")

    record = matches.iloc[0]

    return {
        "id": int(record["id"]),
        "acronym": str(record["acronym"]),
        "name": str(record["name"]),
    }


def atlas_summary(
    atlas: BrainGlobeAtlas,
) -> dict[str, Any]:
    """Return key atlas metadata for reproducibility."""
    return {
        "atlas_name": str(atlas.atlas_name),
        "atlas_version": ".".join(map(str, atlas.local_version or ())),
        "resolution_um": tuple(map(float, atlas.resolution)),
        "orientation": atlas.orientation,
        "shape": tuple(map(int, atlas.shape)),
    }


def export_plane(atlas, index, folder):
    """Freeze matching planes and their dictionary for offline use."""
    from pathlib import Path

    import tifffile

    from spatial_morphology.io.outputs import save_json

    meta = atlas_summary(atlas)
    if not meta["atlas_version"] or len(set(meta["resolution_um"])) != 1:
        raise ValueError("Need a versioned isotropic atlas.")
    template = get_template_plane(atlas, index)
    labels = get_annotation_plane(atlas, index)
    sides = extract_coronal_plane(
        atlas.hemispheres, orientation=atlas.orientation, plane_index=index
    )
    if template.shape != labels.shape or labels.shape != sides.shape:
        raise ValueError("Atlas grids differ.")
    table = atlas.lookup_df[["id", "name", "acronym"]]
    if set(np.unique(labels)) - {0} - set(table.id):
        raise ValueError("Unmapped labels. Verify annotation encoding.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for name, image in zip(
        ("template", "labels", "sides"), (template, labels, sides), strict=True
    ):
        tifffile.imwrite(folder / f"{name}.tif", image)
    table.to_csv(folder / "regions.csv", index=False)
    save_json(dict(meta, ap_index=index, remote=REMOTE), folder / "atlas.json")
