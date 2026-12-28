"""Tests for Allen CCF atlas utilities."""

import numpy as np
import pytest

from spatial_morphology.registration.atlas import (
    extract_coronal_plane,
    get_coronal_axis,
)


def test_coronal_axis_from_asr_orientation():
    """Anterior-posterior axis should be identified correctly."""
    assert get_coronal_axis("asr") == 0


def test_coronal_axis_is_not_assumed_to_be_zero():
    """The orientation string should determine the AP axis."""
    assert get_coronal_axis("sar") == 1


def test_invalid_orientation_rejected():
    """An orientation without an AP direction should fail."""
    with pytest.raises(ValueError):
        get_coronal_axis("slr")


def test_extract_coronal_plane():
    """A coronal plane should preserve the other two dimensions."""
    volume = np.arange(
        4 * 3 * 5
    ).reshape(4, 3, 5)

    plane = extract_coronal_plane(
        volume,
        orientation="asr",
        plane_index=2,
    )

    np.testing.assert_array_equal(
        plane,
        volume[2, :, :],
    )


def test_invalid_plane_index_rejected():
    """An out-of-range coronal plane should fail clearly."""
    volume = np.zeros(
        (4, 3, 5),
        dtype=np.uint16,
    )

    with pytest.raises(IndexError):
        extract_coronal_plane(
            volume,
            orientation="asr",
            plane_index=10,
        )
