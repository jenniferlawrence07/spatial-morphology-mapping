"""Generate a disposable example for the runner and Snakemake."""

from pathlib import Path

from spatial_morphology.demo import build_demo

if __name__ == "__main__":
    build_demo(Path("data/example/demo"))
