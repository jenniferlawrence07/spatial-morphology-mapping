import numpy as np
import pytest

from spatial_morphology.preprocessing.orientation import (
    mirror_points_horizontal,
    validate_hemisphere,
)


def test_hemisphere_validation():
    assert validate_hemisphere("LEFT") == "left"
    with pytest.raises(ValueError):
        validate_hemisphere("bilateral")


def test_mirror_points():
    points = np.array([[0, 5], [9, 5]], dtype=float)
    np.testing.assert_allclose(
        mirror_points_horizontal(points, 10), [[9, 5], [0, 5]]
    )
