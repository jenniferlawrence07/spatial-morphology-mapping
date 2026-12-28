
"""Channel-selection helpers."""

from __future__ import annotations

import numpy as np


def select_channel(
    array: np.ndarray,
    *,
    axes: str | None = None,
    channel_index: int | None = None,
) -> np.ndarray:
    """Return a 2D plane without guessing ambiguous multidimensional layouts."""
    data = np.asarray(array)
    if axes and "".join(a for a in axes.upper() if a in "YX") != "YX":
        raise ValueError("Export in YX order before processing.")
    if data.ndim == 2:
        if channel_index not in (None, 0):
            raise IndexError("Only channel 0 exists.")
        return data
    if axes is None:
        raise ValueError(
            "Multidimensional image requires an axes string (for example CYX or TCZYX)."
        )
    axes = axes.upper()
    if len(axes) != data.ndim:
        raise ValueError("axes length must match array.ndim.")

    index = []
    for axis, size in zip(axes, data.shape, strict=True):
        if axis in {"Y", "X"}:
            index.append(slice(None))
        elif axis in {"C", "S"}:
            if channel_index is None:
                if size != 1:
                    raise ValueError(
                        "Multiple channels/samples present; provide dapi_channel_index explicitly."
                    )
                index.append(0)
            else:
                if not 0 <= channel_index < size:
                    raise IndexError(
                        "channel_index is outside the channel/sample dimension."
                    )
                index.append(channel_index)
        elif axis in {"T", "Z", "I", "Q"}:
            if size != 1:
                raise ValueError(
                    f"Axis {axis} has size {size}; select a plane before calling select_channel."
                )
            index.append(0)
        else:
            raise ValueError(f"Unsupported/ambiguous axis label: {axis!r}")

    plane = data[tuple(index)]
    if plane.ndim != 2:
        raise ValueError(
            f"Selection did not produce a 2D YX plane: {plane.shape}"
        )
    return plane
