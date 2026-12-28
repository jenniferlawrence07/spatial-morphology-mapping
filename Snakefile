configfile: "config/config.yaml"
from spatial_morphology.pipeline import samples
from pathlib import Path

sheet = config["sample_table"]
rows = samples(sheet)
prefix_path = "results/registration/{sample}/"
source_files = sorted(map(str, Path("src").rglob("*.py"))) + ["scripts/run_section.py"]

def extra(wc):
    row = rows.loc[wc.sample]
    files = [row.object_file, row.landmark_file, row.damage_file]
    if row.mode_name == "manual":
        files.append(row.coordinate_file)
    for name in ["labels.tif","sides.tif","atlas.json","regions.csv"]:
        files.append(str(Path(row.atlas_dir)/name))
    return [p for p in files if p]

products = ["cells.csv","errors.csv","roi_labels.tif","roi_qc.csv","overlay.png","qc.json"]

rule all:
    input: expand(prefix_path + "cells.csv",sample=rows.index.tolist())

rule prepare_image:
    input: sheet, source_files, lambda wc: rows.loc[wc.sample].image_file
    output: prefix_path+"registration_image.tif", prefix_path+"scale.json"
    shell: "python scripts/run_section.py prepare {wildcards.sample:q} --sheet {sheet:q}"

rule annotate:
    input: rules.prepare_image.output, extra
    output: [prefix_path + n for n in products]
    shell: "python scripts/run_section.py annotate {wildcards.sample:q} --sheet {sheet:q}"
