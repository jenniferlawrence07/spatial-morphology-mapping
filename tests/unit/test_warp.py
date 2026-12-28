import numpy as np

from spatial_morphology.registration.transforms import GeometricTransform
from spatial_morphology.registration.warp import warp_atlas_to_histology


def test_identity_label_warp():
    labels = np.arange(25, dtype=np.uint16).reshape(5, 5)
    identity = GeometricTransform("projective", ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    warped = warp_atlas_to_histology(
        labels, hist_to_atlas=identity, output_shape=(5, 5), labels=True
    )
    np.testing.assert_array_equal(warped, labels)
