import numpy as np

from spatial_morphology.qc.roi_qc import (
    calculate_region_damage,
    classify_damage_fraction,
)


def test_damage_fraction():
    labels = np.array([[1, 1], [2, 2]])
    damage = np.array([[1, 0], [0, 0]], dtype=bool)
    result = calculate_region_damage(labels, damage).set_index("atlas_region_id")
    assert result.loc[1, "damage_fraction"] == 0.5
    assert result.loc[2, "damage_fraction"] == 0.0


def test_unvalidated_thresholds_do_not_classify():
    assert (
        classify_damage_fraction(0.2, pass_max=None, warn_max=None)
        == "NOT_EVALUATED"
    )
