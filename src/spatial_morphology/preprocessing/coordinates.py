
"""Coordinate-space utilities.

Conventions:

x = horizontal image coordinate = column
y = vertical image coordinate = row

Point arrays are always represented as shape (N, 2) in ``(x, y)`` order.
NumPy image indexing remains ``image[y, x]``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ScaleTransform:
    """Map between full-resolution slide pixels and registration-image pixels."""

    full_width: int
    full_height: int
    registration_width: int
    registration_height: int

    def __post_init__(self) -> None:
        values = (
            self.full_width,
            self.full_height,
            self.registration_width,
            self.registration_height,
        )
        if any(v <= 0 for v in values):
            raise ValueError("All image dimensions must be positive integers.")

    @property
    def scale_x(self) -> float:
        return self.registration_width / self.full_width

    @property
    def scale_y(self) -> float:
        return self.registration_height / self.full_height

    def fullres_to_registration(self, points_xy: np.ndarray) -> np.ndarray:
        points = _as_points(points_xy)
        result = points.copy()
        result[:, 0] *= self.scale_x
        result[:, 1] *= self.scale_y
        return result

    def registration_to_fullres(self, points_xy: np.ndarray) -> np.ndarray:
        points = _as_points(points_xy)
        result = points.copy()
        result[:, 0] /= self.scale_x
        result[:, 1] /= self.scale_y
        return result

    def to_dict(self) -> dict[str, int | float]:
        data = asdict(self)
        data["scale_x"] = self.scale_x
        data["scale_y"] = self.scale_y
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ScaleTransform":
        return cls(
            full_width=int(data["full_width"]),
            full_height=int(data["full_height"]),
            registration_width=int(data["registration_width"]),
            registration_height=int(data["registration_height"]),
        )


def _as_points(points_xy: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=float)
    if points.ndim == 1:
        if points.shape[0] != 2:
            raise ValueError(
                "A single point must contain exactly two values: x, y."
            )
        points = points.reshape(1, 2)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2) in x,y order.")
    if not np.isfinite(points).all():
        raise ValueError("Point coordinates must be finite.")
    return points


def validate_coordinates_in_bounds(
    points_xy: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """Return a boolean mask indicating which x,y points lie inside an image."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    points = _as_points(points_xy)
    x = points[:, 0]
    y = points[:, 1]
    return (x >= 0) & (x < width) & (y >= 0) & (y < height)
