
from spatial_morphology.utils.paths import resolve_project_path


def test_relative_path_resolution(tmp_path):
    assert resolve_project_path(tmp_path, "data/x.tif") == tmp_path / "data/x.tif"
