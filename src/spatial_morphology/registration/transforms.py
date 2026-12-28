"""2D geometric transforms for histology-to-atlas registration."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from skimage.measure import ransac
from skimage.transform import AffineTransform, ProjectiveTransform


@dataclass(frozen=True)
class GeometricTransform:
    model_type: str
    matrix: tuple[tuple[float, float, float], ...]
    source_space: str = "registration_image_xy"
    target_space: str = "atlas_plane_xy"

    @property
    def params(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=float)

    def apply(self, points_xy: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xy, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, 2)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points_xy must have shape (N, 2).")
        homogeneous = np.c_[points, np.ones(len(points))]
        mapped = homogeneous @ self.params.T
        denom = mapped[:, 2]
        if np.isclose(denom, 0).any():
            raise ZeroDivisionError(
                "Projective transform mapped a point to infinity."
            )
        return mapped[:, :2] / denom[:, None]

    def inverse(self) -> "GeometricTransform":
        inv = np.linalg.inv(self.params)
        return GeometricTransform(
            model_type=self.model_type,
            matrix=tuple(tuple(float(v) for v in row) for row in inv),
            source_space=self.target_space,
            target_space=self.source_space,
        )

    def to_dict(self) -> dict:
        result = asdict(self)
        result["matrix"] = [list(row) for row in self.matrix]
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "GeometricTransform":
        matrix = tuple(tuple(float(v) for v in row) for row in data["matrix"])
        return cls(
            model_type=str(data["model_type"]),
            matrix=matrix,
            source_space=str(data.get("source_space", "registration_image_xy")),
            target_space=str(data.get("target_space", "atlas_plane_xy")),
        )


@dataclass(frozen=True)
class FitResult:
    transform: GeometricTransform
    inliers: np.ndarray
    residuals_px: np.ndarray

    def metrics(self) -> dict[str, float | int]:
        residuals = self.residuals_px
        return {
            "n_landmarks": int(len(residuals)),
            "n_inliers": int(self.inliers.sum()),
            "inlier_fraction": float(self.inliers.mean()),
            "mean_residual_px": float(np.mean(residuals)),
            "median_residual_px": float(np.median(residuals)),
            "p95_residual_px": float(np.percentile(residuals, 95)),
            "max_residual_px": float(np.max(residuals)),
        }


def _model_class(model_type: str):
    kind = model_type.strip().lower()
    if kind == "affine":
        return AffineTransform, 3
    if kind == "projective":
        return ProjectiveTransform, 4
    raise ValueError("model_type must be 'affine' or 'projective'.")


def fit_landmark_transform(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    *,
    model_type: str = "projective",
    use_ransac: bool = True,
    residual_threshold_px: float = 8.0,
    max_trials: int = 2000,
) -> FitResult:
    source = np.asarray(source_xy, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source_xy and target_xy must both have shape (N, 2).")
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("Landmark coordinates must be finite.")

    cls, minimum = _model_class(model_type)
    if len(source) < minimum:
        raise ValueError(
            f"{model_type} registration requires at least {minimum} landmarks."
        )

    if use_ransac and len(source) > minimum:
        model, inliers = ransac(
            (source, target),
            cls,
            min_samples=minimum,
            residual_threshold=float(residual_threshold_px),
            max_trials=int(max_trials),
            rng=0,
        )
        if model is None or inliers is None or int(np.sum(inliers)) < minimum:
            raise RuntimeError("RANSAC could not estimate a valid transform.")
    else:
        if hasattr(cls, "from_estimate"):
            model = cls.from_estimate(source, target)
        else:  # pragma: no cover - compatibility with older scikit-image
            model = cls()
            if not model.estimate(source, target):
                raise RuntimeError("Could not estimate landmark transform.")
        inliers = np.ones(len(source), dtype=bool)

    mapped = model(source)
    residuals = np.linalg.norm(mapped - target, axis=1)
    matrix = tuple(tuple(float(v) for v in row) for row in model.params)
    transform = GeometricTransform(model_type=model_type.lower(), matrix=matrix)
    return FitResult(
        transform=transform,
        inliers=np.asarray(inliers, bool),
        residuals_px=residuals,
    )
