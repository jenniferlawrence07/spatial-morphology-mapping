import numpy as np
import pandas as pd

from spatial_morphology.annotation.region_lookup import annotate_object_regions
from spatial_morphology.preprocessing.coordinates import ScaleTransform
from spatial_morphology.registration.transforms import GeometricTransform


def test_region_assignment_identity():
    labels = np.zeros((10, 10), dtype=np.uint16)
    labels[2:6, 2:6] = 42
    hemis = np.ones((10, 10), dtype=np.uint8)
    objects = pd.DataFrame(
        {
            "object_id": [1, 2],
            "slide_id": ["s", "s"],
            "x_px": [3, 9],
            "y_px": [3, 9],
        }
    )
    scale = ScaleTransform(10, 10, 10, 10)
    identity = GeometricTransform("projective", ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    result = annotate_object_regions(
        objects,
        scale_transform=scale,
        hist_to_atlas=identity,
        annotation_plane=labels,
        hemisphere_plane=hemis,
        expected_hemisphere="left",
    )
    assert result.loc[0, "atlas_region_id"] == 42
    assert bool(result.loc[0, "atlas_region_assigned"])
    assert result.loc[1, "atlas_region_id"] == 0
