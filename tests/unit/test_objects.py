import pandas as pd
import pytest

from spatial_morphology.io.objects import validate_object_table


def test_extra_morphology_columns_preserved():
    data = pd.DataFrame(
        {
            "object_id": [1],
            "slide_id": ["s"],
            "x_px": [10],
            "y_px": [20],
            "soma_area": [42.0],
        }
    )
    result = validate_object_table(data)
    assert "soma_area" in result.columns


def test_missing_coordinate_rejected():
    data = pd.DataFrame({"object_id": [1], "slide_id": ["s"], "x_px": [10]})
    with pytest.raises(ValueError):
        validate_object_table(data)
