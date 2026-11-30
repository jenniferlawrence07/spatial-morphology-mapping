
import numpy as np

from spatial_morphology.preprocessing.downsample import downsample_image


def test_downsample_preserves_source_and_shape():
    image = np.arange(800 * 1000, dtype=np.uint16).reshape(800, 1000)
    original = image.copy()
    output, transform = downsample_image(image, max_dimension=250)
    assert output.shape == (200, 250)
    assert transform.scale_x == 0.25
    assert transform.scale_y == 0.25
    np.testing.assert_array_equal(image, original)


def test_no_upscaling():
    image = np.ones((100, 200), dtype=np.uint16)
    output, transform = downsample_image(image, max_dimension=500)
    assert output.shape == image.shape
    assert transform.scale_x == 1
    assert transform.scale_y == 1
