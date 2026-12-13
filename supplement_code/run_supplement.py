#!/usr/bin/env python3
"""Run supplementary audits (D.3-D.6, D.9, D.10, and E) from public survey microdata."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import extensions, recs, selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analyses",
        nargs="+",
        choices=("all", "acs_extensions", "brfss_extensions", "selection", "equalized_odds", "recs"),
        default=["all"],
        help="Supplementary analyses to run (default: all).",
    )
    parser.add_argument("--acs-data", type=Path, default=Path("data/acs"))
    parser.add_argument("--brfss-data", type=Path, default=Path("data/brfss"))
    parser.add_argument("--recs-2020", type=Path, default=Path("data/recs/recs2020_public.csv"))
    parser.add_argument("--recs-2024", type=Path, default=Path("data/recs/recs2024_public.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Output directory for cell-level audit CSVs (default: outputs).",
    )
    args = parser.parse_args()
    selected = set(args.analyses)
    run_all = "all" in selected

    args.output.mkdir(parents=True, exist_ok=True)
    frames = {}
    for survey, fn, path in (
        ("acs", extensions.run_acs, args.acs_data),
        ("brfss", extensions.run_brfss, args.brfss_data),
    ):
        if run_all or f"{survey}_extensions" in selected:
            for name, frame in fn(path).items():
                frames.setdefault(name, []).append(frame)
    for name, parts in frames.items():
        pd.concat(parts, ignore_index=True).to_csv(args.output / f"{name}.csv", index=False)

    if run_all or "selection" in selected:
        acs_dir = args.acs_data if args.acs_data.exists() else None
        brfss_dir = args.brfss_data if args.brfss_data.exists() else None
        if acs_dir is None and brfss_dir is None:
            parser.error("Model selection requires ACS or BRFSS microdata.")
        selection.run_selection_study(acs_dir, brfss_dir, args.output)

    if run_all or "equalized_odds" in selected:
        from . import equalized_odds

        equalized_odds.run_washington_mental_distress(args.brfss_data, args.output)

    if run_all or "recs" in selected:
        recs.run_recs(args.recs_2020, args.recs_2024, args.output)


if __name__ == "__main__":
    main()
