#!/usr/bin/env python
"""Interactively collect paired histology/atlas landmarks with matplotlib."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tifffile


def _click_on_axis(fig, axis, instruction: str) -> tuple[float, float]:
    print(instruction)
    while True:
        clicked: list[tuple[float, float]] = []

        def handler(event):
            if (
                event.inaxes is axis
                and event.xdata is not None
                and event.ydata is not None
            ):
                clicked.append((float(event.xdata), float(event.ydata)))

        cid = fig.canvas.mpl_connect("button_press_event", handler)
        while not clicked and plt.fignum_exists(fig.number):
            plt.pause(0.05)
        fig.canvas.mpl_disconnect(cid)
        if not plt.fignum_exists(fig.number):
            raise KeyboardInterrupt("Landmark collection cancelled.")
        if clicked:
            return clicked[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--histology", required=True)
    parser.add_argument("--atlas", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    if args.n < 7 or Path(args.output).exists():
        parser.error("Use at least 7 pairs and a new output path.")

    hist = tifffile.imread(args.histology)
    atlas = tifffile.imread(args.atlas)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(hist, cmap="gray")
    axes[0].set_title("Histology")
    axes[1].imshow(atlas, cmap="gray")
    axes[1].set_title("Allen CCF plane")
    fig.suptitle(
        "Pair landmarks: histology first, atlas second. Close window to cancel."
    )
    plt.tight_layout()
    plt.show(block=False)

    rows = []
    try:
        for i in range(args.n):
            hist_pt = _click_on_axis(
                fig, axes[0], f"{i + 1}/{args.n}: click histology landmark"
            )
            atlas_pt = _click_on_axis(
                fig, axes[1], f"{i + 1}/{args.n}: click matching atlas landmark"
            )
            rows.append(
                {
                    "point_id": i + 1,
                    "role": "check" if i >= args.n - 3 else "fit",
                    "hist_x_px": hist_pt[0],
                    "hist_y_px": hist_pt[1],
                    "atlas_x_px": atlas_pt[0],
                    "atlas_y_px": atlas_pt[1],
                    "enabled": True,
                    "notes": "",
                }
            )
            axes[0].plot(*hist_pt, "o")
            axes[0].text(*hist_pt, str(i + 1))
            axes[1].plot(*atlas_pt, "o")
            axes[1].text(*atlas_pt, str(i + 1))
            fig.canvas.draw_idle()
    except KeyboardInterrupt:
        print("Cancelled; no landmark file written.")
        return
    finally:
        plt.close(fig)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} landmark pairs to {out}")


if __name__ == "__main__":
    main()
