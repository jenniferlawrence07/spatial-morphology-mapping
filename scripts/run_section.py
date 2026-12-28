"""Dispatch preparation or annotation for one sample."""

from argparse import ArgumentParser
from pathlib import Path

from spatial_morphology.pipeline import annotate, prepare, samples


def main():
    parser = ArgumentParser()
    parser.add_argument("step", choices=["prepare", "annotate"])
    parser.add_argument("sample")
    parser.add_argument("--sheet", default="metadata/samples.csv")
    args = parser.parse_args()
    row = samples(args.sheet).loc[args.sample]
    folder = Path("results/registration") / args.sample
    action = prepare if args.step == "prepare" else annotate
    action(row, folder)
    print(folder)


if __name__ == "__main__":
    main()
