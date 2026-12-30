"""Browse Allen coronal planes and optionally compare a DAPI section."""

import argparse
from functools import lru_cache
from pathlib import Path
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from spatial_morphology.registration import atlas
import tifffile as tif
from matplotlib.widgets import Button, TextBox
from skimage.segmentation import find_boundaries

from spatial_morphology.io.outputs import load_json
from spatial_morphology.registration.atlas import (
    atlas_summary,
    export_plane,
    get_annotation_plane,
    get_template_plane,
    load_allen_ccf,
)
from spatial_morphology.registration.prepare_registration import (
    prepare_registration_input,
)


def load_dapi(path, channel, max_dim):
    """Prepare an unregistered DAPI image."""

    #Verify image format
    if path.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Use a full-resolution TIFF or OME-TIFF export.")

    #Prepare DAPI image
    result = prepare_registration_input(
        path,
        channel_index=channel,
        max_dimension=max_dim,
    )

    #Verify coordinate mapping
    if result.preview_only or not result.coordinate_mapping_supported:
        raise ValueError("A full-resolution coordinate mapping is required.")

    return result.image


def limits(image, mask=None):
    """Calculate image display limits."""

    #Extract pixel intensities
    values = image if mask is None else image[mask]
    values = values[np.isfinite(values)]

    if not values.size:
        return 0, 1

    #Calculate intensity percentiles
    low, high = np.percentile(values, [1, 99.8])

    #Handle limited intensity variation
    if low >= high:
        low, high = float(values.min()), float(values.max())

    return (low, high) if low < high else (low, low + 1)


class Browser:
    """Interactive anatomical atlas browser."""

    def __init__(
        self,
        atlas,
        index,
        root,
        dapi=None,
        side="both",
        row=None,
        results=Path("results/qc"),
    ):

        #Store sample and atlas information
        self.row = row
        self.dapi = dapi
        self.results = Path(results)
        self.atlas = atlas
        self.meta = atlas_summary(atlas)
        self.root = Path(root)
        self.side = side
        self.borders = True

        #Verify anatomical orientation
        self.orientation = self.meta["orientation"].lower()

        if self.orientation not in ("asl", "asr"):
            raise ValueError("Expected ASL or ASR.")

        #Retrieve atlas dimensions
        self.count, self.height, self.width = self.meta["shape"]
        #Create anatomical region lookup
        table = atlas.lookup_df.set_index("id")

        #Verify unique anatomical region IDs
        if not table.index.is_unique:
            raise ValueError("Duplicate anatomical region IDs.")

        self.names = table[["acronym", "name"]].to_dict("index")

        #Cache recently accessed atlas planes
        self.read = lru_cache(maxsize=6)(self.read_plane)

        #Create atlas and optional DAPI panels
        self.fig, axes = plt.subplots(
            1,
            2 if dapi is not None else 1,
            figsize=(14, 8) if dapi is not None else (11, 8),
            squeeze=False,
        )

        self.fig.subplots_adjust(
            left=0.03,
            right=0.97,
            top=0.88,
            bottom=0.23,
        )

        self.ax = axes[0, -1]

        #Display experimental DAPI image
        if dapi is not None:
            hist = axes[0, 0]

            low, high = limits(dapi)

            hist.imshow(
                dapi,
                cmap="gray",
                vmin=low,
                vmax=high,
                origin="upper",
            )

            hist.set_title("DAPI  |  unregistered")
            hist.set_axis_off()

        #Display atlas metadata
        self.fig.suptitle(
            f"{self.meta['atlas_name']}   "
            f"{self.meta['atlas_version']}   "
            f"{self.meta['resolution_um'][0]:g} µm   "
            f"{self.orientation.upper()}"
        )

        #Create anatomical information display
        self.info = self.fig.text(
            0.5,
            0.172,
            "",
            ha="center",
            fontsize=10,
        )

        #Create status display
        self.status = self.fig.text(
            0.5,
            0.035,
            "",
            ha="center",
            fontsize=9,
        )

        #Create AP index input
        self.box = TextBox(
            self.fig.add_axes([0.085, 0.085, 0.09, 0.05]),
            "AP ",
        )

        self.box.on_submit(self.jump)

        #Define interactive buttons
        self.buttons = []

        actions = [
            ("−10", lambda: self.move(-10)),
            ("−1", lambda: self.move(-1)),
            ("+1", lambda: self.move(1)),
            ("+10", lambda: self.move(10)),
            ("Borders", self.toggle),
            ("Side", self.cycle),
            ("Export", self.save),
        ]

        #Enable cellular export for configured samples
        if row is not None:
            actions.append(("Cell CSV", self.export_cells))

        #Create button locations and functions
        for i, (name, action) in enumerate(actions):
            area = self.fig.add_axes(
                [0.19 + i * 0.10, 0.085, 0.092, 0.05]
            )

            button = Button(area, name)

            button.on_clicked(
                lambda event, fn=action: fn()
            )

            self.buttons.append(button)

        #Display initial atlas plane
        self.show(index)

        #Connect mouse and keyboard controls
        for event, fn in [
            ("motion_notify_event", self.hover),
            ("scroll_event", self.scroll),
            ("key_press_event", self.key),
        ]:
            self.fig.canvas.mpl_connect(event, fn)

    def read_plane(self, index):
        """Load a single coronal atlas plane."""

        #Extract matching template and annotation
        template = get_template_plane(self.atlas, index)
        labels = get_annotation_plane(self.atlas, index)

        #Verify image dimensions
        if not (
            template.shape
            == labels.shape
            == (self.height, self.width)
        ):
            raise ValueError("Atlas grids disagree.")

        #Verify anatomical labels
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Expected integer labels.")

        #Verify template intensities
        if not np.isfinite(template).all():
            raise ValueError("Invalid template values.")

        #Check anatomical region dictionary
        ids = set(np.unique(labels)) - {0}

        if not ids.issubset(self.names):
            raise ValueError("Unrecognized region IDs.")

        return template, labels

    def show(self, index):
        """Display the selected anatomical plane."""

        #Verify AP index
        if not 0 <= index < self.count:
            raise ValueError(
                f"Choose an AP index from 0 to {self.count - 1}."
            )

        #Load anatomical plane
        template, labels = self.read(index)

        #Calculate image contrast
        low, high = limits(template, labels != 0)

        if not labels.any():
            low, high = limits(template)

        #Update current anatomical data
        self.index = index
        self.labels = labels

        #Clear previous atlas image
        self.ax.clear()

        #Display anatomical template
        self.ax.imshow(
            template,
            cmap="gray",
            vmin=low,
            vmax=high,
            origin="upper",
            interpolation="nearest",
        )

        #Identify anatomical boundaries
        edge = find_boundaries(labels, mode="inner")

        #Generate transparent boundary overlay
        overlay = np.zeros(
            (*edge.shape, 4),
            dtype=np.uint8,
        )

        #Assign cyan boundary color
        overlay[edge] = [0, 235, 255, 195]

        #Display anatomical boundaries
        self.lines = self.ax.imshow(
            overlay,
            origin="upper",
            interpolation="nearest",
        )

        self.lines.set_visible(self.borders)
        self.ax.set_axis_off()

        #Update browser instructions
        self.info.set_text(
            "Hover over the atlas to identify a region."
        )

        self.status.set_text(
            "Arrows or scroll to browse. Enter an AP index to jump."
        )

        self.view()

    def hemisphere(self, x):
        """Determine anatomical hemisphere from the x-coordinate."""

        #Identify the first half of the atlas
        first = x < round(self.width / 2)

        return "left" if first == (self.orientation == "asl") else "right"

    def view(self):
        """Update the displayed hemisphere."""

        #Calculate anatomical midpoint
        mid = round(self.width / 2)

        start, stop = 0, self.width

        #Select requested hemisphere
        if self.side != "both":
            if self.side == self.hemisphere(0):
                stop = mid
            else:
                start = mid

        #Adjust display without modifying atlas coordinates
        self.ax.set_xlim(start - 0.5, stop - 0.5)

        title = f"{self.side} hemisphere"

        if self.side == "both":
            title = (
                f"{self.hemisphere(start).upper()} to "
                f"{self.hemisphere(stop - 1).upper()}"
            )

        #Display AP index and orientation
        self.ax.set_title(
            f"AP index {self.index}  |  {title}"
        )

        self.fig.canvas.draw_idle()

    def describe(self, x, y):
        """Retrieve anatomical information at a selected coordinate."""

        #Convert cursor coordinates to pixel indices
        x = int(np.floor(x + 0.5))
        y = int(np.floor(y + 0.5))

        #Verify coordinate bounds
        if not (
            0 <= x < self.width
            and 0 <= y < self.height
        ):
            return ""

        #Retrieve anatomical region ID
        region = int(self.labels[y, x])

        #Identify background
        if not region:
            return f"Background   x={x}  y={y}"

        #Retrieve anatomical metadata
        row = self.names[region]

        return (
            f"{row['acronym']}  |  "
            f"{row['name']}  |  "
            f"ID {region}  |  "
            f"{self.hemisphere(x)}  |  "
            f"x={x}  y={y}"
        )

    def hover(self, event):
        """Display anatomical information under the cursor."""

        text = ""

        #Retrieve cursor position
        if (
            event.inaxes is self.ax
            and event.xdata is not None
            and event.ydata is not None
        ):
            text = self.describe(
                event.xdata,
                event.ydata,
            )

        #Update anatomical information
        if text != self.info.get_text():
            self.info.set_text(text)
            self.fig.canvas.draw_idle()

    def message(self, text):
        """Display browser status messages."""

        print(text)

        self.status.set_text(text[:115])
        self.fig.canvas.draw_idle()

    def jump(self, value):
        """Navigate to a specified AP index."""

        #Ignore empty entries
        if not str(value).strip():
            return

        try:
            index = int(value)

            if index != self.index:
                self.show(index)

        except Exception as exc:
            self.message(
                f"AP {self.index} still displayed. {exc}"
            )

        finally:
            #Clear AP input
            self.box.eventson = False
            self.box.set_val("")
            self.box.eventson = True

    def move(self, step):
        """Move through adjacent atlas planes."""

        #Prevent navigation outside atlas dimensions
        self.jump(
            min(
                self.count - 1,
                max(0, self.index + step),
            )
        )

    def scroll(self, event):
        """Navigate atlas planes using mouse scrolling."""

        if event.inaxes is self.ax and event.step:
            self.move(1 if event.step > 0 else -1)

    def toggle(self):
        """Toggle anatomical boundaries."""

        self.borders = not self.borders
        self.lines.set_visible(self.borders)
        self.fig.canvas.draw_idle()

    def cycle(self):
        """Cycle through hemisphere views."""

        self.side = {
            "both": "left",
            "left": "right",
            "right": "both",
        }[self.side]

        self.view()

    def key(self, event):
        """Define keyboard navigation controls."""

        #Ignore navigation while entering an AP index
        if self.box.capturekeystrokes:
            return

        #Define directional navigation
        steps = {
            "left": -1,
            "right": 1,
            "up": 10,
            "down": -10,
        }

        if event.key in steps:
            self.move(steps[event.key])

        elif event.key == "b":
            self.toggle()

        elif event.key == "h":
            self.cycle()

        elif event.key == "e":
            self.save()

    def save(self):
        """Export the selected anatomical plane."""

        #Retrieve atlas version and resolution
        version = self.meta["atlas_version"]
        spacing = self.meta["resolution_um"][0]

        #Generate output directory
        folder = self.root / (
            f"allen_{version}_{spacing:g}um_ap{self.index:04d}"
        )

        try:
            #Prevent export of empty anatomical planes
            if not self.labels.any():
                raise ValueError(
                    "Choose a plane with annotated tissue."
                )

            exists = folder.exists()

            #Export plane if it does not already exist
            if not exists:
                export_plane(
                    self.atlas,
                    self.index,
                    folder,
                )

            #Validate exported anatomical data
            self.check_cache(folder)

            self.message(
                f"{'Verified' if exists else 'Saved'} {folder}"
            )

        except Exception as exc:
            self.message(f"Export unsuccessful. {exc}")

    def export_cells(self):
        """Export anatomically annotated cellular metadata."""

        try:
            path = self.annotate_sample()

            self.message(f"Saved {path}")

        except Exception as exc:
            self.message(
                f"Cell export unsuccessful. {exc}"
            )

    def annotate_sample(self):
        """Register and annotate a configured experimental sample."""

        from spatial_morphology.pipeline import annotate, prepare

        row = self.row

        #Verify sample configuration
        if row is None or self.dapi is None:
            raise ValueError(
                "Use --sample with a configured section."
            )

        #Verify selected AP plane
        if int(row.atlas_ap_index) != self.index:
            raise ValueError(
                "Selected AP differs from the landmarked sample plane."
            )

        #Verify anatomical hemisphere
        if self.side not in ("both", row.hemisphere):
            raise ValueError(
                "Displayed side differs from the recorded hemisphere."
            )

        #Verify cellular coordinate system
        if row.frame != "full_image_px":
            raise ValueError(
                "Verify the cell coordinate frame before mapping."
            )

        #Verify annotated tissue
        if not self.labels.any():
            raise ValueError("No annotated tissue.")

        #Check selected atlas files
        self.check_cache(Path(row.atlas_dir))

        #Verify cellular metadata and landmarks
        for name in [row.object_file, row.landmark_file]:
            if not Path(name).is_file():
                raise FileNotFoundError(
                    f"Missing input: {name}"
                )

        #Create independent output directory
        self.results.mkdir(
            parents=True,
            exist_ok=True,
        )

        folder = Path(
            mkdtemp(
                prefix=f"{row.sample_id}_ap{self.index:04d}_",
                dir=self.results,
            )
        )

        print(f"Running section QC in {folder}")

        #Prepare experimental DAPI image
        prepare(row, folder)

        #Verify DAPI image consistency
        if not np.array_equal(
            self.dapi,
            tif.imread(folder / "registration_image.tif"),
        ):
            raise ValueError(
                "DAPI changed during this session. Recheck landmarks."
            )

        #Register tissue and annotate cellular coordinates
        annotate(row, folder)

        return folder / "cells.csv"

    def check_cache(self, folder):
        """Verify previously exported atlas files."""

        #Load cached atlas metadata
        meta = load_json(folder / "atlas.json")

        expected = dict(
            self.meta,
            ap_index=self.index,
        )

        #Compare cached and selected atlas metadata
        for key, value in expected.items():
            if meta.get(key) != (
                list(value) if isinstance(value, tuple) else value
            ):
                raise ValueError(
                    f"Unexpected cached {key}. "
                    "Use a new output directory."
                )

        #Retrieve selected anatomical plane
        template, labels = self.read(self.index)

        #Verify cached anatomical images
        for file, data in [
            ("template.tif", template),
            ("labels.tif", labels),
        ]:
            other = tif.imread(folder / file)

            if (
                other.dtype != data.dtype
                or not np.array_equal(other, data)
            ):
                raise ValueError(
                    f"Cached {file} differs from the selected plane."
                )

        #Load hemisphere assignments
        sides = tif.imread(folder / "sides.tif")

        first = 1 if self.orientation == "asl" else 2

        #Generate expected hemisphere assignments
        expected = np.where(
            np.arange(self.width) < round(self.width / 2),
            first,
            3 - first,
        )

        #Verify hemisphere consistency
        if sides.shape != labels.shape or not np.all(sides == expected):
            raise ValueError("Unexpected hemisphere labels.")

        #Load anatomical dictionary
        table = pd.read_csv(
            folder / "regions.csv",
            keep_default_na=False,
        )

        #Set anatomical region index
        table = table.set_index("id")

        #Verify unique anatomical region IDs
        if not table.index.is_unique:
            raise ValueError("Duplicate cached anatomical region IDs.")

        #Create anatomical metadata dictionary
        records = table.to_dict("index")

        #Verify anatomical region metadata
        for region in set(np.unique(labels)) - {0}:
            if records.get(region) != self.names[region]:
                raise ValueError(
                    f"Check dictionary entry {region}."
                            )

def main():
    """Initialize the interactive atlas browser."""

    parser = argparse.ArgumentParser(description=__doc__)

    #Define atlas parameters
    parser.add_argument("--index", type=int, default=660)
    parser.add_argument("--version", default="2017")

    #Select DAPI image or configured sample
    source = parser.add_mutually_exclusive_group()

    source.add_argument("--dapi", type=Path)

    source.add_argument(
        "--sample",
        help="Enable cell export for a landmarked sample.",
    )

    #Define sample metadata location
    parser.add_argument(
        "--sheet",
        type=Path,
        default=Path("metadata/samples.csv"),
    )

    #Define cellular output location
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/qc"),
    )

    #Define image preprocessing parameters
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--max-dim", type=int, default=2000)

    #Define hemisphere selection
    parser.add_argument(
        "--side",
        choices=["both", "left", "right"],
        default="both",
    )

    #Define atlas output location
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/atlas"),
    )

    args = parser.parse_args()

    #Verify image parameters
    if args.channel < 0 or args.max_dim < 1:
        parser.error("Check channel and image dimensions.")

    #Verify interactive matplotlib backend
    if plt.get_backend().lower() == "agg":
        parser.error(
            "Use an interactive backend. "
            "On macOS try MPLBACKEND=MacOSX."
        )

    dapi = None
    row = None

    #Load experimental sample metadata
    if args.sample:
        print(
            "Sample mode uses the sheet for DAPI, channel, "
            "size, side, AP and release."
        )

        from spatial_morphology.pipeline import samples

        row = samples(args.sheet).loc[args.sample]

        #Verify experimental atlas selection
        if (
            row.atlas_ap_index in ("", "VERIFY")
            or row.atlas_version in ("", "VERIFY")
        ):
            parser.error(
                "Select a plane with --dapi before configuring --sample."
            )

        #Retrieve sample-specific parameters
        args.index = int(row.atlas_ap_index)
        args.version = row.atlas_version
        args.channel = int(row.dapi_channel_index)
        args.max_dim = int(row.max_dim)
        args.dapi = Path(row.image_file)
        args.side = row.hemisphere

    #Load experimental DAPI image if provided
    if args.dapi:
        dapi = load_dapi(
            args.dapi,
            args.channel,
            args.max_dim,
        )

    #Load Allen anatomical atlas
    atlas = load_allen_ccf(args.version)

    #Verify atlas release
    if atlas_summary(atlas)["atlas_version"] != args.version:
        parser.error(
            "Loaded atlas release differs from requested release."
        )

    #Disable conflicting matplotlib keyboard shortcuts
    with plt.rc_context(
        {
            "keymap.back": [],
            "keymap.forward": [],
            "keymap.home": [],
            "keymap.xscale": [],
            "keymap.yscale": [],
        }
    ):

        #Initialize atlas browser
        browser = Browser(
            atlas,
            args.index,
            args.out,
            dapi,
            args.side,
            row,
            args.results,
        )

        #Display interactive window
        plt.show()
        plt.close(browser.fig)


if __name__ == "__main__":
    main()
