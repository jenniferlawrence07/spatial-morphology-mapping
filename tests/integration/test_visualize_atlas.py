"""Integration tests for anatomical atlas visualization."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import tifffile as tif


#Load visualization script
viewer = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "scripts/visualize_atlas.py"
    )
)


@pytest.fixture
def plane(tmp_path):
    """Generate a synthetic anatomical atlas plane."""

    #Create temporary atlas directory
    folder = tmp_path / "plane"
    folder.mkdir()

    #Define atlas metadata
    meta = dict(
        atlas_name="test",
        atlas_version="2017",
        ap_index=2,
        orientation="asl",
        shape=[3, 8, 12],
        resolution_um=[10] * 3,
    )

    #Save atlas metadata
    (folder / "atlas.json").write_text(json.dumps(meta))

    #Create anatomical region dictionary
    (folder / "regions.csv").write_text(
        "id,name,acronym\n484682500,Test,T\n"
    )

    #Generate coordinate grids
    y, x = np.indices((8, 12))

    #Generate anatomical template
    tif.imwrite(
        folder / "template.tif",
        (x * y).astype("float32"),
    )

    #Generate anatomical annotations
    tif.imwrite(
        folder / "labels.tif",
        np.where(y > 1, 484682500, 0).astype("int32"),
    )

    #Generate hemisphere assignments
    tif.imwrite(
        folder / "sides.tif",
        np.where(x < 6, 1, 2).astype("uint8"),
    )

    return folder


def test_render_keeps_cache_unchanged(plane, tmp_path):
    """Verify figure generation and preservation of atlas data."""

    #Record original atlas files
    before = {
        f.name: f.read_bytes()
        for f in plane.iterdir()
    }

    #Define output path
    out = tmp_path / "preview.png"

    #Generate visualization
    viewer["render"](plane, out)

    #Verify PNG generation
    assert out.read_bytes().startswith(b"\x89PNG")

    #Verify original files remain unchanged
    assert before == {
        f.name: f.read_bytes()
        for f in plane.iterdir()
    }


def test_reversed_sides(plane):
    """Verify detection of reversed hemispheres."""

    #Load hemisphere mask
    path = plane / "sides.tif"

    #Reverse hemisphere assignments
    tif.imwrite(path, 3 - tif.imread(path))

    #Verify incorrect orientation is rejected
    with pytest.raises(ValueError, match="Hemisphere"):
        viewer["inspect_plane"](plane)


def test_flat_template(plane):
    """Verify detection of insufficient intensity variation."""

    #Generate a uniform anatomical template
    tif.imwrite(
        plane / "template.tif",
        np.ones((8, 12), dtype="float32"),
    )

    #Verify uniform template is rejected
    with pytest.raises(ValueError, match="intensity"):
        viewer["inspect_plane"](plane)
