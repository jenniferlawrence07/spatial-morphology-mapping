from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from spatial_morphology.demo import build_demo
from spatial_morphology.io.adapters import read_cells
from spatial_morphology.pipeline import annotate, damage_report, prepare, samples
from spatial_morphology.registration.atlas import lookup_structure
from spatial_morphology.registration.fit import fit_section


@pytest.fixture
def row(tmp_path):
    root = tmp_path / "demo"
    build_demo(root)
    return samples(root / "samples.csv").loc["DEMO"]


def test_complete(row, tmp_path):
    prepare(row, tmp_path)
    cells = annotate(row, tmp_path)
    assert cells.atlas_region_id.tolist() == [11, 22, 0]
    assert cells.object_id.tolist() == ["01", "02", "03"]
    assert cells.qc_status.tolist() == ["review", "damaged", "unassigned"]
    assert cells.branches.tolist() == ["8", "7", "3"]
    assert (tmp_path / "overlay.png").is_file()


def test_halo(row):
    row.mode_name = "halo"
    row.halo_image = "slide"
    pd.DataFrame(
        [["slide", "001", 4, 8, 2, 10, 12]],
        columns=[
            "Image Location",
            "Object Id",
            "XMin",
            "XMax",
            "YMin",
            "YMax",
            "Branch Points",
        ],
    ).to_csv(row.object_file, index=False)
    cells = read_cells(row)
    assert cells.loc[0, ["x_px", "y_px", "Branch Points"]].tolist() == [
        6,
        6,
        "12",
    ]
    row.halo_image = "another"
    with pytest.raises(ValueError):
        read_cells(row)


def test_manual(row, tmp_path):
    data = read_cells(row)
    row.mode_name = "manual"
    row.coordinate_file = tmp_path / "coords.csv"
    data[["object_id", "slide_id", "branches"]].to_csv(
        row.object_file, index=False
    )
    data.iloc[::-1].to_csv(row.coordinate_file, index=False)
    assert read_cells(row).set_index("object_id").loc["01", "x_px"] == 21
    data.iloc[:2].to_csv(row.coordinate_file, index=False)
    with pytest.raises(ValueError):
        read_cells(row)


def test_holdout(row):
    pairs = pd.read_csv(row.landmark_file)
    pairs.loc[6, "atlas_x_px"] += 4
    pairs.to_csv(row.landmark_file, index=False)
    shape = (64, 96)
    model, _, qc = fit_section(
        row.landmark_file, shape, np.ones(shape), 1, 10, "no"
    )
    np.testing.assert_allclose(model.params, np.eye(3), atol=1e-8)
    assert qc["held_out"]["max_landmark_error_um"] == pytest.approx(40)


@pytest.mark.parametrize(
    "field,value",
    [
        ("atlas_ap_index", "5"),
        ("hemisphere", "right"),
        ("reflection", "yes"),
        ("frame", "um"),
    ],
)
def test_reject_mismatch(row, tmp_path, field, value):
    prepare(row, tmp_path)
    row[field] = value
    with pytest.raises(ValueError):
        annotate(row, tmp_path)


def test_unknown_damage():
    roi, mask = damage_report(np.ones((2, 3)), "")
    assert mask is None and roi.damage_fraction.isna().all()


def test_dictionary():
    atlas = SimpleNamespace(
        lookup_df=pd.DataFrame(dict(id=[11], name=["A"], acronym=["a"]))
    )
    assert lookup_structure(atlas, 11)["name"] == "A"
    assert lookup_structure(atlas, 0) is None
    with pytest.raises(KeyError):
        lookup_structure(atlas, 22)


@pytest.mark.parametrize("whole", [True, False])
def test_review(whole):
    from spatial_morphology.qc.review import apply_review

    cells = pd.DataFrame(
        dict(
            sample_id=["A"] * 3,
            atlas_region_id=["11"] * 3,
            qc_status=["review", "damaged", "boundary_review"],
            atlas_region_assigned=["True"] * 3,
            qc_damage_here=["False", "True", "False"],
        )
    )
    decisions = pd.DataFrame(
        [
            dict(
                sample_id="A",
                atlas_region_id="*" if whole else "11",
                decision="exclude" if whole else "include",
                reviewer="JL",
                reason="test",
            )
        ]
    )
    assert apply_review(cells, decisions).qc_include.tolist() == [
        not whole,
        False,
        False,
    ]


def test_center_scaling():
    from spatial_morphology.annotation.region_lookup import (
        annotate_object_regions,
    )
    from spatial_morphology.preprocessing.coordinates import ScaleTransform
    from spatial_morphology.registration.transforms import GeometricTransform

    cells = pd.DataFrame({"x_px": [1.5], "y_px": [1.5]})
    out = annotate_object_regions(
        cells,
        scale_transform=ScaleTransform(40, 40, 10, 10),
        hist_to_atlas=GeometricTransform("affine", np.eye(3)),
        annotation_plane=np.ones((10, 10), int),
    )
    assert out.registration_x_px.iloc[0] == 0
