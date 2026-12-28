import numpy as np

from spatial_morphology.registration.transforms import fit_landmark_transform


def test_affine_transform_recovery():
    source = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
    target = source * np.array([2.0, 3.0]) + np.array([5.0, -4.0])
    fit = fit_landmark_transform(
        source, target, model_type="affine", use_ransac=False
    )
    np.testing.assert_allclose(fit.transform.apply(source), target, atol=1e-6)


def test_projective_identity():
    source = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
    fit = fit_landmark_transform(
        source, source, model_type="projective", use_ransac=False
    )
    np.testing.assert_allclose(fit.transform.apply(source), source, atol=1e-6)
