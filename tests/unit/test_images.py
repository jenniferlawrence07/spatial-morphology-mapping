
from pathlib import Path

import numpy as np
import pytest
import tifffile

from spatial_morphology.io.images import inspect_tiff, load_tiff_plane


def test_tiff_load(tmp_path: Path):
    path = tmp_path / "test.tif"
    image = np.arange(100, dtype=np.uint16).reshape(10, 10)
    tifffile.imwrite(path, image)
    report = inspect_tiff(path)
    assert report["levels"][0]["width"] == 10
    loaded = load_tiff_plane(path)
    np.testing.assert_array_equal(loaded.array, image)


def test_missing_image():
    with pytest.raises(FileNotFoundError):
        inspect_tiff("does_not_exist.tif")
