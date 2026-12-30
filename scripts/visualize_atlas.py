"""Visualize anatomical atlas planes and verify spatial consistency."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import tifffile as tif
from skimage.segmentation import find_boundaries

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def inspect_plane(folder):
    """Validate anatomical atlas data."""

    #Load atlas metadata
    meta = json.loads((folder / "atlas.json").read_text())

    #Load anatomical images
    template, labels, sides = [
        tif.imread(folder / name)
        for name in ("template.tif", "labels.tif", "sides.tif")
    ]

    #Verify atlas orientation
    orientation = meta["orientation"].lower()

    if orientation not in ("asl", "asr"):
        raise ValueError("Expected ASL or ASR orientation.")

    #Verify image dimensions
    if not (
        template.shape
        == labels.shape
        == sides.shape
        == tuple(meta["shape"][1:])
    ):
        raise ValueError("Plane shapes do not match the atlas metadata.")

    #Check for invalid intensity values
    if not np.isfinite(template).all():
        raise ValueError("Template has non-finite intensities.")

    #Verify anatomical region IDs
    if not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("Expected nonnegative integer region IDs.")

    #Load anatomical region dictionary
    regions = pd.read_csv(folder / "regions.csv", keep_default_na=False)

    #Identify unique anatomical regions
    ids = np.unique(labels[labels != 0])

    #Verify anatomical region assignments
    if (
        not ids.size
        or regions.id.duplicated().any()
        or not np.isin(ids, regions.id).all()
    ):
        raise ValueError("Check tissue labels and the region dictionary.")

    #Determine hemisphere orientation
    first = 1 if orientation == "asl" else 2

    #Calculate image midpoint
    mid = round(sides.shape[1] / 2)

    #Verify hemisphere assignments
    if not (
        np.all(sides[:, :mid] == first)
        and np.all(sides[:, mid:] == 3 - first)
    ):
        raise ValueError(
            "Hemisphere split disagrees with orientation and 1=L, 2=R."
        )

    #Extract tissue intensities
    values = template[labels != 0]

    #Calculate intensity percentiles
    low, median, high = np.percentile(values, [1, 50, 99])

    print(
        f"Annotated pixels | p1={low:.3f}  "
        f"median={median:.3f}  p99={high:.3f}"
    )

    #Verify intensity variation
    if high <= low:
        raise ValueError("Insufficient template intensity variation.")

    print(
        f"{len(ids)} nonzero IDs | {orientation} | "
        f"{labels.shape} | split at x={mid}"
    )

    return meta, template, labels, sides, low, high


def render(folder, out):
    """Generate anatomical atlas visualization."""

    #Validate atlas data
    meta, template, labels, sides, low, high = inspect_plane(folder)

    #Verify output location
    if (
        out.suffix.lower() != ".png"
        or out.resolve().is_relative_to(folder.resolve())
    ):
        raise ValueError("Choose a PNG output outside the atlas cache.")

    #Convert anatomical IDs to sequential display indices
    ids, inverse = np.unique(labels, return_inverse=True)

    #Generate anatomical color palette
    palette = plt.get_cmap("hsv")(
        (np.arange(len(ids)) * 0.618034) % 1
    )

    #Adjust color intensity
    palette[:, :3] = 0.2 + 0.72 * palette[:, :3]

    #Assign background color
    palette[ids == 0] = (0.04, 0.06, 0.1, 1)

    #Map colors to anatomical regions
    colors = palette[inverse.reshape(labels.shape)]

    #Identify anatomical boundaries
    border = find_boundaries(labels, mode="inner")

    #Generate transparent boundary overlay
    rgba = np.zeros((*labels.shape, 4), dtype=np.float32)

    #Assign cyan boundary color
    rgba[border] = (0.1, 0.95, 1, 0.78)

    #Create figure
    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10.5), layout="constrained"
    )

    a, b, c, d = axes.flat

    #Define image display settings
    opts = dict(origin="upper", interpolation="nearest")

    #Display anatomical template
    for ax in (a, d):
        ax.imshow(
            template,
            cmap="gray",
            vmin=low,
            vmax=high,
            **opts,
        )

    #Display anatomical annotations
    b.imshow(colors, **opts)

    #Display hemispheres
    c.imshow(
        np.where(labels != 0, sides, 0),
        vmin=0,
        vmax=2,
        cmap=ListedColormap(["#0a0f19", "#419fbe", "#ac81d7"]),
        **opts,
    )

    #Overlay anatomical boundaries
    d.imshow(rgba, **opts)

    #Define panel titles
    titles = [
        "A   Anatomical Template",
        "B   Anatomical Region IDs",
        "C   Hemispheres    1 = Left    2 = Right",
        "D   Anatomical Boundaries",
    ]

    #Determine anatomical orientation labels
    left, right = (
        ("L", "R")
        if meta["orientation"].lower() == "asl"
        else ("R", "L")
    )

    #Format figure panels
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", pad=8)
        ax.set_axis_off()

        #Add hemisphere labels
        for x, side in [(0.04, left), (0.96, right)]:
            ax.text(
                x,
                0.94,
                side,
                transform=ax.transAxes,
                ha="center",
                color="white",
                weight="bold",
                bbox=dict(fc="black", alpha=0.65),
            )

    #Add atlas metadata
    fig.suptitle(
        f"{meta['atlas_name']}   |   "
        f"{meta['atlas_version']}   |   "
        f"AP index {meta['ap_index']}   |   "
        f"{meta['resolution_um'][0]:g} µm   |   "
        f"{meta['orientation'].upper()}",
        fontsize=15,
    )

    #Create output directory
    out.parent.mkdir(parents=True, exist_ok=True)

    #Save visualization
    fig.savefig(out, dpi=180)
    plt.close(fig)

    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    #Define input and output paths
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", required=True, type=Path)

    args = parser.parse_args()

    render(args.folder, args.out)