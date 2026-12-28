"""Print the live atlas details and optionally cache a single AP plane."""

from argparse import ArgumentParser

from spatial_morphology.registration.atlas import (
    atlas_summary,
    export_plane,
    load_allen_ccf,
)


def main():
    p = ArgumentParser()
    p.add_argument("--version")
    p.add_argument("--index", type=int)
    p.add_argument("--out")
    args = p.parse_args()
    atlas = load_allen_ccf(args.version)
    print(atlas_summary(atlas))
    if args.index is not None:
        if not args.out:
            p.error("Supply --out for the cache.")
        export_plane(atlas, args.index, args.out)


if __name__ == "__main__":
    main()
