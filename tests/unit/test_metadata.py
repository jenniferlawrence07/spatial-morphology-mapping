
import pandas as pd
import pytest

from spatial_morphology.io.metadata import validate_sample_metadata


def base_table():
    return pd.DataFrame(
        {
            "sample_id": ["s1"],
            "mouse_id": ["m1"],
            "slide_id": ["slide1"],
            "hemisphere": ["left"],
            "image_file": ["x.tif"],
        }
    )


def test_valid_metadata():
    result = validate_sample_metadata(base_table())
    assert result.loc[0, "hemisphere"] == "left"


def test_invalid_hemisphere_rejected():
    data = base_table()
    data.loc[0, "hemisphere"] = "both"
    with pytest.raises(ValueError):
        validate_sample_metadata(data)
