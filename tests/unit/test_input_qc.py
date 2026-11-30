
import pandas as pd

from spatial_morphology.qc.input_qc import object_coordinate_qc


def test_coordinate_qc_counts_bad_objects():
    objects = pd.DataFrame({"x_px": [1, 20], "y_px": [1, 1]})
    result = object_coordinate_qc(objects, width=10, height=10)
    assert result["coordinates_in_bounds"] == 1
    assert result["coordinates_out_of_bounds"] == 1
