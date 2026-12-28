"""Small invented data with known answers and no Allen download."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import tifffile as tif

from .registration.atlas import export_plane


def build_demo(root):
    root.mkdir(parents=True, exist_ok=False)
    y, x = np.indices((64, 96))
    tissue = ((x - 36) / 30) ** 2 + ((y - 32) / 26) ** 2 < 1
    labels = np.where(tissue, np.where(x < 36, 11, 22), 0).astype("uint32")
    sides = np.where(x < 72, 1, 2).astype("uint8")
    template = (labels * 8).astype("uint8")
    tif.imwrite(root / "image.tif", template)
    tif.imwrite(root / "damage.tif", ((x == 46) & tissue).astype("uint8"))
    atlas = SimpleNamespace(
        atlas_name="FAKE",
        local_version=(1, 0),
        resolution=(10,) * 3,
        orientation="asr",
        shape=(1, 64, 96),
        template=template[None],
        annotation=labels[None],
        hemispheres=sides[None],
        lookup_df=pd.DataFrame(
            dict(id=[11, 22], name=["Demo A", "Demo B"], acronym=["A", "B"])
        ),
    )
    export_plane(atlas, 0, root / "plane")
    pairs = pd.DataFrame(
        [(14, 23), (17, 46), (56, 19), (53, 48), (24, 31), (39, 15), (45, 40)],
        columns=["hist_x_px", "hist_y_px"],
    )
    pairs["atlas_x_px"] = pairs.hist_x_px
    pairs["atlas_y_px"] = pairs.hist_y_px
    pairs["role"] = ["fit"] * 4 + ["check"] * 3
    pairs.to_csv(root / "pairs.csv", index=False)
    pd.DataFrame(
        dict(
            slide_id=["L1"] * 3,
            object_id=["01", "02", "03"],
            x_px=[21, 46, 90],
            y_px=[30, 32, 2],
            branches=[8, 7, 3],
        )
    ).to_csv(root / "objects.csv", index=False)
    row = dict(
        sample_id="DEMO",
        mouse_id="M1",
        section_id="01",
        slide_id="L1",
        hemisphere="left",
        image_file=root / "image.tif",
        dapi_channel_index=0,
        max_dim=96,
        mode_name="points",
        object_file=root / "objects.csv",
        coordinate_file="",
        halo_image="",
        frame="full_image_px",
        atlas_dir=root / "plane",
        atlas_name="FAKE",
        atlas_version="1.0",
        atlas_ap_index=0,
        landmark_file=root / "pairs.csv",
        reflection="no",
        damage_file=root / "damage.tif",
    )
    pd.DataFrame([row]).to_csv(root / "samples.csv", index=False)
