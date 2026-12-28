import numpy as np

from spatial_morphology.preprocessing.coordinates import (
    ScaleTransform,
    validate_coordinates_in_bounds,
)


def test_round_trip_coordinates():
    transform = ScaleTransform(40000, 30000, 2000, 1500)
    points = np.array([[0.0, 0.0], [10000.0, 12000.0], [39999.0, 29999.0]])
    recovered = transform.registration_to_fullres(
        transform.fullres_to_registration(points)
    )
    np.testing.assert_allclose(recovered, points)


def test_independent_xy_scaling():
    transform = ScaleTransform(1000, 800, 250, 100)
    point = np.array([[400.0, 400.0]])
    mapped = transform.fullres_to_registration(point)
    np.testing.assert_allclose(mapped, [[100.0, 50.0]])


def test_bounds():
    points = np.array([[0, 0], [9, 9], [10, 5], [-1, 2]])
    np.testing.assert_array_equal(
        validate_coordinates_in_bounds(points, width=10, height=10),
        [True, True, False, False],
    )
