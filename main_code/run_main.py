#!/usr/bin/env python3
"""Run all main-paper ACS (4 tasks x 4 arms) and BRFSS (2 tasks) fairness audits."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import acs, brfss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--survey",
        choices=("all", "acs", "brfss"),
        default="all",
        help="Survey to audit (default: all).",
    )
    parser.add_argument(
        "--acs-data",
        type=Path,
        default=Path("data/acs"),
        help="Directory containing 2021/ and 2022/ ACS PUMS person CSVs.",
    )
    parser.add_argument(
        "--brfss-data",
        type=Path,
        default=Path("data/brfss"),
        help="Directory containing LLCP2023.XPT and LLCP2024.XPT.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Output directory for cell-level audit CSVs (default: outputs).",
    )
    args = parser.parse_args()

    if args.survey in ("all", "acs"):
        acs.run_main(args.acs_data, args.output)
    if args.survey in ("all", "brfss"):
        brfss.run_main(args.brfss_data, args.output)


if __name__ == "__main__":
    main()
