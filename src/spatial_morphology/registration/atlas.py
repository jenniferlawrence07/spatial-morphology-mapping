from __future__ import annotations

from typing import Any

import numpy as np
from brainglobe_atlasapi import BrainGlobeAtlas


ALLEN_CCF_NAME = "allen-adult-mouse-ccf-stereotaxic-atlas"
ALLEN_CCF_VERSION = "2020"
ALLEN_CCF_RESOLUTION_UM = 10

#Load Allen Mouse CCF atlas using BrainGlobeAtlas
def load_allen_ccf() -> BrainGlobeAtlas:
    """Load the Allen Mouse CCF."""
    return BrainGlobeAtlas(
        ALLEN_CCF_NAME,
        resolution=ALLEN_CCF_RESOLUTION_UM,
        version=ALLEN_CCF_VERSION,
    )

#Define coronal axis based on atlas orientation
def get_coronal_axis(orientation: str) -> int:
    """Return the atlas axis corresponding to anterior-posterior position."""
    orientation = orientation.lower()

    for axis, direction in enumerate(orientation):
        if direction in {"a", "p"}:
            return axis

    raise ValueError(
        "Atlas orientation does not contain an anterior-posterior axis: "
        f"{orientation!r}"
    )

#Extract 2D coronal plane from 3D atlas volume
def extract_coronal_plane(
    volume: Any,
    *,
    orientation: str,
    plane_index: int,
) -> np.ndarray:
    """Extract one 2D coronal plane from a 3D atlas volume."""
    array = np.asarray(volume)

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

    return np.take(
        array,
        indices=plane_index,
        axis=axis,
    )

#Get coronal plane from Allen anatomical template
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

    matches = atlas.lookup_df.loc[
        atlas.lookup_df["id"] == int(structure_id)
    ]

    if matches.empty:
        raise KeyError(
            f"Allen structure ID {structure_id} was not found."
        )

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
        "atlas_name": ALLEN_CCF_NAME,
        "atlas_version": ALLEN_CCF_VERSION,
        "resolution_um": tuple(atlas.resolution),
        "orientation": atlas.orientation,
        "shape": tuple(atlas.shape),
    }
