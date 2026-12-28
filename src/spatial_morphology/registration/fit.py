"""Fit one section and estimate error using withheld anatomy."""

import numpy as np

from ..preprocessing.coordinates import validate_coordinates_in_bounds
from ..qc.registration_qc import landmark_metrics
from .landmarks import landmark_arrays, load_landmarks
from .transforms import fit_landmark_transform


def fit_section(path, hist_shape, sides, expected, spacing, reflection):
    pairs = load_landmarks(path)
    source, target = landmark_arrays(pairs)
    for xy, shape in ((source, hist_shape), (target, sides.shape)):
        if len(np.unique(xy, axis=0)) != len(xy):
            raise ValueError("Repeated landmark, including across roles.")
        if not validate_coordinates_in_bounds(
            xy, width=shape[1], height=shape[0]
        ).all():
            raise ValueError("Landmark outside image.")
    x, y = np.rint(target).astype(int).T
    if (
        (x >= sides.shape[1]).any()
        or (y >= sides.shape[0]).any()
        or (sides[y, x] != expected).any()
    ):
        raise ValueError("Check atlas hemisphere.")
    train = pairs.role.eq("fit").to_numpy()
    check = pairs.role.eq("check").to_numpy()
    if train.sum() < 4 or check.sum() < 3 or not (train | check).all():
        raise ValueError("Use >=4 fit and >=3 independent check landmarks.")
    for xy in (source[train], target[train]):
        if np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
            raise ValueError("Collinear fit points.")
    fit = fit_landmark_transform(
        source[train], target[train], model_type="affine", use_ransac=False
    )
    det = np.linalg.det(fit.transform.params[:2, :2])
    if not np.isfinite(det) or np.isclose(det, 0):
        raise ValueError("Singular transform.")
    if reflection not in ("yes", "no") or (det < 0) != (reflection == "yes"):
        raise ValueError("Unexpected reflection. Verify tissue orientation.")
    errors = np.linalg.norm(fit.transform.apply(source) - target, axis=1)
    pairs["error_um"] = errors * spacing
    metrics = {
        "determinant": float(det),
        "fit": fit.metrics(),
        "held_out": landmark_metrics(errors[check], atlas_resolution_um=spacing),
    }
    return fit.transform, pairs, metrics
