from pathlib import Path

import numpy as np
import tifffile

from spatial_morphology.registration.prepare_registration import (
    prepare_registration_input,
)


def test_prepare_registration_tiff(tmp_path: Path):
    path = tmp_path / "dapi.tif"
    image = np.arange(800 * 1000, dtype=np.uint16).reshape(800, 1000)
    tifffile.imwrite(path, image)
    prepared = prepare_registration_input(
        path, max_dimension=250, channel_index=0
    )
    assert prepared.image.shape == (200, 250)
    assert prepared.scale_transform is not None
    assert prepared.coordinate_mapping_supported
