"""Join reviewed ROI decisions, preserving excluded and unresolved objects."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd


def apply_review(cells, decisions):
    # Pair an exact region with this sample. An asterisk excludes the section.
    keys = ["sample_id", "atlas_region_id"]
    if (
        decisions.duplicated(keys).any()
        or not decisions.decision.isin(["include", "exclude"]).all()
    ):
        raise ValueError("Use one include or exclude per region.")
    if (
        decisions[["reviewer", "reason"]]
        .fillna("")
        .apply(lambda c: c.str.strip().eq(""))
        .any()
        .any()
    ):
        raise ValueError("Document the reviewer and reason.")
    if (
        set(decisions.sample_id) != set(cells.sample_id)
        or len(set(cells.sample_id)) != 1
    ):
        raise ValueError("Review one matching section at a time.")
    if decisions.atlas_region_id.eq("*").any():
        if len(decisions) != 1 or decisions.iloc[0].decision != "exclude":
            raise ValueError("Only a single whole-section exclusion can use *.")
        result = cells.copy()
        for key in ["decision", "reviewer", "reason"]:
            result["qc_" + key] = decisions.iloc[0][key]
    else:
        decisions = decisions[keys + ["decision", "reviewer", "reason"]].rename(
            columns={
                key: "qc_" + key for key in ("decision", "reviewer", "reason")
            }
        )
        result = cells.merge(
            decisions, on=keys, how="left", validate="many_to_one"
        )
    result["qc_include"] = (
        result.qc_decision.eq("include")
        & result.qc_status.eq("review")
        & result.atlas_region_assigned.eq("True")
        & result.qc_damage_here.eq("False")
    )
    return result


def main():
    p = ArgumentParser()
    for name in ["cells", "decisions", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cells, decisions = [
        pd.read_csv(path, dtype=str, keep_default_na=False)
        for path in (args.cells, args.decisions)
    ]
    apply_review(cells, decisions).to_csv(args.out, index=False, mode="x")


if __name__ == "__main__":
    main()
