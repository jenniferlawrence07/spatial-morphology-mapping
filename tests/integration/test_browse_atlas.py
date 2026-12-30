"""Integration tests for the interactive anatomical atlas browser."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile as tif

from spatial_morphology.demo import build_demo
from spatial_morphology.pipeline import samples


#Load atlas browser script
viewer = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "scripts/browse_atlas.py"
    )
)


@pytest.fixture
def browser(tmp_path):
    """Generate a synthetic atlas and experimental section."""

    #Create temporary demonstration data
    root = tmp_path / "demo"

    build_demo(root)

    #Load synthetic sample metadata
    row = samples(root / "samples.csv").loc["DEMO"]

    #Load anatomical landmarks
    pairs = pd.read_csv(row.landmark_file)

    #Introduce a five-pixel translation
    pairs["atlas_x_px"] += 5

    pairs.to_csv(
        row.landmark_file,
        index=False,
    )

    #Load synthetic DAPI image
    image = viewer["load_dapi"](
        Path(row.image_file),
        0,
        96,
    )

    #Load synthetic anatomical annotations
    labels = tif.imread(root / "plane/labels.tif")

    #Shift anatomical labels by five pixels
    labels = np.pad(
        labels,
        ((0, 0), (5, 91)),
    )

    #Assign a large anatomical region ID
    labels[labels == 11] = 484682500

    #Shift anatomical template
    plane = np.pad(
        image,
        ((0, 0), (5, 91)),
    )

    #Generate hemisphere assignments
    sides = np.where(
        np.indices(plane.shape)[1] < 96,
        1,
        2,
    ).astype("uint8")

    #Create synthetic atlas
    atlas = SimpleNamespace(
        atlas_name="FAKE",
        local_version=(1, 0),
        resolution=(10,) * 3,
        orientation="asl",
        shape=(2, 64, 192),
        template=np.stack([plane, plane]),
        annotation=np.stack(
            [labels, np.zeros_like(labels)]
        ),
        hemispheres=np.stack([sides, sides]),
        lookup_df=pd.DataFrame(
            dict(
                id=[484682500, 22],
                name=["Test A", "Test B"],
                acronym=["A", "B"],
            )
        ),
    )

    #Initialize synthetic atlas browser
    app = viewer["Browser"](
        atlas,
        0,
        root,
        image,
        "left",
        row,
        root / "results",
    )

    #Define atlas cache location
    row.atlas_dir = str(
        root / "allen_1.0_10um_ap0000"
    )

    yield app

    #Close temporary figure
    plt.close(app.fig)


def test_controls(browser):
    """Verify interactive atlas controls."""

    #Verify anatomical region identification
    assert "484682500" in browser.describe(26, 30)

    #Verify background identification
    assert "Background" in browser.describe(0, 0)

    #Toggle anatomical boundaries
    browser.key(SimpleNamespace(key="b"))

    assert not browser.lines.get_visible()

    #Change hemisphere
    browser.cycle()

    assert browser.side == "right"

    #Verify displayed hemisphere coordinates
    assert browser.ax.get_xlim() == (95.5, 191.5)

    #Navigate to the next AP plane
    browser.scroll(
        SimpleNamespace(
            inaxes=browser.ax,
            step=1,
        )
    )

    assert browser.index == 1

    #Verify anatomical labels update
    assert "Background" in browser.describe(26, 30)

    #Prevent navigation outside atlas dimensions
    browser.move(1)

    assert browser.index == 1

    #Reject invalid AP entries
    browser.jump("invalid")

    assert browser.index == 1

    #Test direct AP selection
    browser.box.set_val("0")

    assert browser.index == 0


def test_cache(browser):
    """Verify atlas export and hemisphere validation."""

    #Export anatomical plane
    browser.save()

    folder = Path(browser.row.atlas_dir)

    #Verify cached atlas files
    browser.check_cache(folder)

    #Verify exported template dimensions
    assert tif.imread(
        folder / "template.tif"
    ).shape == (64, 192)

    #Load hemisphere mask
    path = folder / "sides.tif"

    #Intentionally reverse hemisphere assignments
    tif.imwrite(
        path,
        3 - tif.imread(path),
    )

    #Verify reversed hemispheres are rejected
    with pytest.raises(ValueError, match="hemisphere"):
        browser.check_cache(folder)

    #Record existing hemisphere data
    before = path.read_bytes()

    #Attempt to export an existing atlas plane
    browser.save()

    #Verify existing data are preserved
    assert before == path.read_bytes()


def test_cell_export(browser):
    """Verify cellular annotation and metadata preservation."""

    #Export synthetic anatomical plane
    browser.save()

    #Retrieve original cellular metadata
    source = Path(browser.row.object_file)

    before = source.read_bytes()

    #Register and annotate synthetic cells
    out = browser.annotate_sample()

    #Load annotated cellular metadata
    cells = pd.read_csv(
        out,
        dtype=str,
        keep_default_na=False,
    )

    #Verify original cellular data remain unchanged
    assert source.read_bytes() == before

    #Verify cell identifiers
    assert cells.object_id.tolist() == [
        "01",
        "02",
        "03",
    ]

    #Verify morphology measurements
    assert cells.branches.tolist() == [
        "8",
        "7",
        "3",
    ]

    #Verify anatomical assignments
    assert cells.atlas_acronym.tolist() == [
        "A",
        "B",
        "",
    ]

    #Verify cellular quality control
    assert cells.qc_status.tolist() == [
        "review",
        "damaged",
        "unassigned",
    ]

    #Verify recovery of the five-pixel translation
    np.testing.assert_allclose(
        cells.atlas_x_px.astype(float),
        [26, 51, 95],
    )


def test_mismatch(browser):
    """Verify rejection of inconsistent registration parameters."""

    #Select an incorrect AP plane
    browser.move(1)

    #Reject mismatched AP selection
    with pytest.raises(ValueError, match="AP"):
        browser.annotate_sample()

    #Restore original AP plane
    browser.move(-1)

    #Select incorrect hemisphere
    browser.cycle()

    #Reject mismatched hemisphere
    with pytest.raises(ValueError, match="side"):
        browser.annotate_sample()

    #Change hemisphere display
    browser.cycle()

    #Introduce unconfirmed coordinate metadata
    browser.row.frame = "unconfirmed"

    #Reject unconfirmed coordinate systems
    with pytest.raises(ValueError, match="coordinate frame"):
        browser.annotate_sample()
