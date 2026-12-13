#!/usr/bin/env python3
"""Generate main-paper Tables 1-4 and Figures 2-4."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ACS_TASKS = ("Employment", "Income", "Mobility", "Public Coverage")
ACS_COLORS = {
    "Employment": "#2474A6",
    "Income": "#7B5AA6",
    "Mobility": "#C77C11",
    "Public Coverage": "#218A6B",
}
ACS_STATES = ("CT", "IN", "MO", "TN", "WI")
BRFSS_TASKS = ("Diabetes", "Mental Distress")
STATUS_ORDER = ("within_tolerance", "indeterminate", "beyond_tolerance")


def as_bool(series: pd.Series) -> pd.Series:
    return series.eq(True) | series.astype(str).str.lower().eq("true")


def emit(frame: pd.DataFrame, out_dir: Path, stem: str) -> None:
    frame.to_csv(out_dir / f"{stem}.csv", index=False)


def summarize_cells(frame: pd.DataFrame, **keys: object) -> dict[str, object]:
    row: dict[str, object] = dict(keys)
    row["cells"] = int(len(frame))
    row["paired_evidence"] = int(as_bool(frame["paired_evidence"]).sum())
    row["weighting_changes"] = int(frame["u_iid_status"].ne(frame["w_iid_status"]).sum())
    if "design_se_ratio" in frame.columns:
        row["median_se_ratio"] = float(frame["design_se_ratio"].median())
    row["covariance_changes"] = int(frame["w_iid_status"].ne(frame["w_design_status"]).sum())
    return row


def build_main_tables(
    acs_all: pd.DataFrame,
    brfss_all: pd.DataFrame,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate main-paper Tables 1-4 from ACS and BRFSS cell-level outputs."""
    acs_ok = acs_all[as_bool(acs_all["assessable"])].copy()
    brfss_ok = brfss_all[as_bool(brfss_all["assessable"])].copy()
    acs_primary = acs_ok[
        acs_ok["classifier"].eq("logistic") & acs_ok["training_weight"].eq("unit")
    ].copy()

    # Table 1: Cross-study audit summary
    t1_rows = []
    for survey, df, order in (
        ("ACS", acs_primary, ACS_TASKS),
        ("BRFSS", brfss_ok, BRFSS_TASKS),
    ):
        for task in order:
            part = df[df["task"].eq(task)]
            if len(part):
                t1_rows.append(summarize_cells(part, survey=survey, task=task))
        t1_rows.append(summarize_cells(df, survey=survey, task="All"))
    emit(pd.DataFrame(t1_rows), out_dir, "main_table1_audit_results")

    # Table 2: Status transitions from U-IID to W-Design
    t2_rows = []
    for survey, df in (("ACS", acs_primary), ("BRFSS", brfss_ok)):
        for before in STATUS_ORDER:
            counts = {
                after: int(
                    (df["u_iid_status"].eq(before) & df["w_design_status"].eq(after)).sum()
                )
                for after in STATUS_ORDER
            }
            t2_rows.append({"survey": survey, "u_iid_status": before, **counts})
    emit(pd.DataFrame(t2_rows), out_dir, "main_table2_transitions")

    # Table 3: ACS results across classifier families and training weights
    t3_rows = []
    for clf, wt in (
        ("logistic", "unit"),
        ("logistic", "person"),
        ("forest", "unit"),
        ("forest", "person"),
    ):
        part = acs_ok[acs_ok["classifier"].eq(clf) & acs_ok["training_weight"].eq(wt)]
        if len(part):
            t3_rows.append(summarize_cells(part, classifier=clf, training_weight=wt))
    emit(pd.DataFrame(t3_rows), out_dir, "main_table3_model_specifications")

    # Table 4: ACS results by intersection depth
    t4_rows = []
    for depth, group in acs_primary.groupby("depth", sort=True):
        t4_rows.append(
            {
                "depth": int(depth),
                "cells": int(len(group)),
                "median_change_pp": float(100.0 * group["paired_estimate"].abs().median()),
                "median_group_neff": float(group["effective_n_group"].median()),
                "median_paired_se_pp": float(100.0 * group["paired_se"].median()),
                "paired_evidence_pct": float(100.0 * as_bool(group["paired_evidence"]).mean()),
            }
        )
    emit(pd.DataFrame(t4_rows), out_dir, "main_table4_intersection_depth")
    return acs_primary, brfss_ok


def build_main_figures(acs_primary: pd.DataFrame, out_dir: Path) -> None:
    """Generate main-paper empirical figures (Figures 2, 3a, 3b, and 4)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    metric_rows = [(task, ep) for task in ACS_TASKS for ep in ("ERR", "FPR", "FNR")]
    positions = np.arange(len(metric_rows), 0, -1)
    labels = [f"{task[0]}  {ep}" for task, ep in metric_rows]

    # Figure 2: Disparity shifts
    fig, ax = plt.subplots(figsize=(3.25, 1.96))
    rng = np.random.default_rng(20260720)
    max_shift = 100.0 * float(acs_primary["paired_estimate"].max())
    for y, (task, ep) in zip(positions, metric_rows):
        sub = acs_primary[acs_primary["task"].eq(task) & acs_primary["endpoint"].eq(ep)]
        evidence = as_bool(sub["paired_evidence"]).to_numpy()
        x = 100.0 * sub["paired_estimate"].to_numpy(dtype=float)
        jitter = rng.uniform(-0.17, 0.17, len(sub))
        ax.scatter(
            x[~evidence], y + jitter[~evidence], s=6.2, color="#777777", alpha=0.33, linewidths=0
        )
        ax.scatter(
            x[evidence], y + jitter[evidence], s=10.5, color=ACS_COLORS[task], linewidths=0
        )
        if len(sub) and np.isclose(x.max(), max_shift):
            idx = int(x.argmax())
            ax.annotate(
                f"{x[idx]:+.1f}",
                (x[idx], y + jitter[idx]),
                xytext=(-3, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=9,
            )
    ax.axvline(0.0, color="#555555", ls="--", lw=0.8)
    ax.set(yticks=positions, yticklabels=labels, xlabel="W-IID minus U-IID disparity (pp)")
    ax.set_xlim(
        min(-9.0, 100.0 * float(acs_primary["paired_estimate"].min()) - 1.0),
        max(26.5, max_shift + 1.0),
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(pad=1.5)
    fig.tight_layout(pad=0.18)
    fig.savefig(out_dir / "point_shift_ranges.pdf")
    plt.close(fig)

    # Figures 3a & 3b: Status-change heatmaps
    for is_weighting, stem, fig_w, left, right, show_y in (
        (True, "channel_change_weighting", 1.71, 0.095, 0.995, True),
        (False, "channel_change_design", 1.57, 0.010, 0.990, False),
    ):
        work = acs_primary.copy()
        work["changed"] = (
            work["u_iid_status"].ne(work["w_iid_status"])
            if is_weighting
            else work["w_iid_status"].ne(work["w_design_status"])
        )
        agg = work.groupby(["task", "state"])["changed"].agg(["sum", "size"])
        counts = agg["sum"].unstack().reindex(index=ACS_TASKS, columns=ACS_STATES)
        sizes = agg["size"].unstack().reindex(index=ACS_TASKS, columns=ACS_STATES)

        fig, ax = plt.subplots(figsize=(fig_w, 1.18))
        ax.imshow(counts / sizes, cmap="Blues", vmin=0.0, vmax=0.27, aspect="auto")
        for i in range(len(ACS_TASKS)):
            for j in range(len(ACS_STATES)):
                frac = float(counts.iloc[i, j]) / float(sizes.iloc[i, j])
                ax.text(
                    j,
                    i,
                    f"{int(counts.iloc[i, j])}/{int(sizes.iloc[i, j])}",
                    fontfamily="TeX Gyre Heros Cn",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if frac >= 0.19 else "#202020",
                )
        ax.set(
            xticks=range(len(ACS_STATES)),
            xticklabels=ACS_STATES,
            xlabel="Audit state",
        )
        if show_y:
            ax.set(yticks=range(len(ACS_TASKS)), yticklabels=[task[0] for task in ACS_TASKS])
        else:
            ax.set(yticks=[])
        ax.tick_params(length=0, pad=1.8, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.subplots_adjust(left=left, right=right, bottom=0.31, top=0.985)
        fig.savefig(out_dir / f"{stem}.pdf")
        plt.close(fig)

    # Figure 4: Standard-error ratio boxplots
    values = [
        acs_primary.loc[
            acs_primary["task"].eq(task) & acs_primary["endpoint"].eq(ep),
            "design_se_ratio",
        ].to_numpy(dtype=float)
        for task, ep in metric_rows
    ]
    fig, ax = plt.subplots(figsize=(3.25, 1.96))
    boxes = ax.boxplot(
        values,
        vert=False,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        whis=(5, 95),
        flierprops={"marker": ".", "markersize": 2, "alpha": 0.65},
        medianprops={"color": "#202020"},
    )
    for box, (task, _) in zip(boxes["boxes"], metric_rows):
        box.set_facecolor(ACS_COLORS[task])
        box.set_alpha(0.52)
    ax.axvline(1.0, color="#555555", ls="--", lw=0.8)
    ax.set(yticks=positions, yticklabels=labels, xlabel="Standard error ratio, W-Design / W-IID")
    ax.set_xlim(
        min(0.68, float(acs_primary["design_se_ratio"].min()) - 0.02),
        max(1.38, float(acs_primary["design_se_ratio"].max()) + 0.02),
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(pad=1.5)
    fig.tight_layout(pad=0.18)
    fig.savefig(out_dir / "design_se_ratios.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, default=Path("cell_outputs"))
    parser.add_argument("--output", type=Path, default=Path("report/main"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    primary, _ = build_main_tables(
        pd.read_csv(args.cells / "acs_cells.csv"),
        pd.read_csv(args.cells / "brfss_cells.csv"),
        args.output,
    )
    build_main_figures(primary, args.output)


if __name__ == "__main__":
    main()
