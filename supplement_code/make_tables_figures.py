#!/usr/bin/env python3
"""Generate supplementary audit tables and figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from main_code import acs, brfss
from main_code.make_tables_figures import (
    ACS_COLORS, ACS_TASKS, BRFSS_TASKS, STATUS_ORDER, as_bool, emit, summarize_cells,
)
from .selection import evaluate_selected_models


BRFSS_SHORT = {"Diabetes": "D", "Mental Distress": "MD"}
BRFSS_COLORS = {"Diabetes": "#2474A6", "Mental Distress": "#C77C11"}


def classify_bounds(lower: pd.Series, upper: pd.Series, tau: float) -> np.ndarray:
    return np.where(
        (lower >= -tau) & (upper <= tau),
        "within_tolerance",
        np.where((upper < -tau) | (lower > tau), "beyond_tolerance", "indeterminate"),
    )


def survey_context(acs_dir, brfss_dir, acs_primary, brfss_ok, out):
    """Use the original survey years for sample counts and primary model performance."""
    def metrics(task, state, y, pred, w):
        return dict(
            task=task, state=state, audit_n=len(y),
            prevalence_u=100 * y.mean(), prevalence_w=100 * np.average(y, weights=w),
            accuracy_u=100 * (y == pred).mean(),
            accuracy_w=100 * np.average(y == pred, weights=w),
        )

    def context(rows, cells, name):
        sizes = cells[cells.endpoint.eq("ERR")].groupby(["task", "state"]).agg(
            raw_min=("raw_group", "min"), raw_median=("raw_group", "median"),
            effective_min=("effective_n_group", "min"),
            effective_median=("effective_n_group", "median"),
        )
        emit(pd.DataFrame(rows).merge(sizes, on=["task", "state"]), out, name)

    if acs_dir:
        rows = []
        for state in acs.STATES:
            train_raw = acs.read_state_year(acs_dir, 2021, state)
            audit_raw = acs.read_state_year(acs_dir, 2022, state)
            for task in acs.TASKS:
                train = acs.prepare(train_raw, task)
                audit = acs.prepare(audit_raw, task)
                _, pred = acs.fit_and_predict(task, train, audit, "logistic")
                row = metrics(task.name, state, audit.label.to_numpy(), pred, audit.PWGTP)
                rows.append(dict(training_n=len(train), **row))
        counts = pd.DataFrame(rows).groupby("task", as_index=False)[["training_n", "audit_n"]].sum()
        emit(counts, out, "supp_acs_sample_sizes")
        context(rows, acs_primary, "supp_acs_context")

    if brfss_dir:
        train = brfss.read_xpt(brfss_dir / "LLCP2023.XPT")
        audit = brfss.read_xpt(brfss_dir / "LLCP2024.XPT")
        counts = [{"year": 2023, "all": len(train)}, {"year": 2024, "all": len(audit)}]
        rows, design = [], []
        for code, state in brfss.STATES.items():
            sub = audit[audit["_STATE"].eq(code)]
            strata = sub.groupby("_STSTR")["_PSU"].nunique()
            design.append(dict(state=state, records=len(sub), psus=strata.sum(),
                               strata=len(strata), singleton_strata=strata.eq(1).sum()))
        for task in brfss.TASKS:
            xt, yt, train_ok = brfss.task_data(train, task)
            xa, ya, audit_ok = brfss.task_data(audit, task)
            counts[0][task.name], counts[1][task.name] = train_ok.sum(), audit_ok.sum()
            for code, state in brfss.STATES.items():
                t = train_ok & train["_STATE"].eq(code).to_numpy()
                a = audit_ok & audit["_STATE"].eq(code).to_numpy()
                _, pred = brfss.fit_and_predict(xt.loc[t], yt[t], xa.loc[a])
                rows.append(metrics(task.name, state, ya[a], pred, audit.loc[a, "_LLCPWT"]))
        emit(pd.DataFrame(counts), out, "supp_brfss_sample_sizes")
        emit(pd.DataFrame(design), out, "supp_brfss_design")
        context(rows, brfss_ok, "supp_brfss_context")


def build_supplement_from_cells(
    acs_all: pd.DataFrame,
    brfss_all: pd.DataFrame,
    acs_primary: pd.DataFrame,
    brfss_ok: pd.DataFrame,
    cells_dir: Path,
    out_dir: Path,
) -> None:
    """Generate supplementary tables and figures from available cell-level outputs."""
    groups = acs_primary[["depth", "group"]].drop_duplicates().sort_values("depth", kind="stable")
    emit(groups, out_dir, "supp_groups")

    # Assessability (Table 2)
    acs_p_all = acs_all[
        acs_all["classifier"].eq("logistic") & acs_all["training_weight"].eq("unit")
    ]
    assess_rows = []
    for survey, df, order in (
        ("ACS", acs_p_all, ACS_TASKS),
        ("BRFSS", brfss_all, BRFSS_TASKS),
    ):
        for task in order:
            part = df[df["task"].eq(task)]
            supported = int(as_bool(part["assessable"]).sum())
            assess_rows.append(
                {
                    "survey": survey,
                    "task": task,
                    "candidates": int(len(part)),
                    "supported": supported,
                    "excluded": int(len(part) - supported),
                }
            )
    emit(pd.DataFrame(assess_rows), out_dir, "supp_assessability")

    # State grids, transitions, and paired breakdowns (Tables 7-13)
    for survey, df in (("acs", acs_primary), ("brfss", brfss_ok)):
        work = df.copy()
        work["weighting"] = work["u_iid_status"].ne(work["w_iid_status"])
        work["covariance"] = work["w_iid_status"].ne(work["w_design_status"])
        work["paired"] = as_bool(work["paired_evidence"])
        grid = (
            work.groupby(["task", "state"], sort=True)
            .agg(
                cells=("group", "size"),
                paired=("paired", "sum"),
                weighting=("weighting", "sum"),
                covariance=("covariance", "sum"),
                weighting_fraction=("weighting", "mean"),
                covariance_fraction=("covariance", "mean"),
                median_se_ratio=("design_se_ratio", "median"),
            )
            .reset_index()
        )
        emit(grid, out_dir, f"supp_{survey}_state_grid")

        if survey == "brfss":
            matrix = pd.crosstab(work.u_iid_status, work.w_iid_status).reindex(
                index=STATUS_ORDER, columns=STATUS_ORDER, fill_value=0
            )
            emit(matrix.reset_index(), out_dir, "supp_brfss_weight_transitions")
            continue

        for a, b, label in (
            ("u_iid_status", "w_iid_status", "weight"),
            ("w_iid_status", "w_design_status", "design"),
        ):
            changed = work.loc[work[a].ne(work[b])]
            counts = pd.crosstab(changed.task, changed[a] + "_to_" + changed[b])
            counts = counts.reindex(ACS_TASKS, fill_value=0)
            counts.loc["All"] = counts.sum()
            emit(counts.reset_index(), out_dir, f"supp_acs_{label}_transitions")

        paired_rows = []
        for task, group in list(work.groupby("task", sort=True)) + [("All", work)]:
            paired_rows.append(
                {
                    "task": task,
                    "cells": int(len(group)),
                    "paired_evidence": int(group["paired"].sum()),
                    "positive": int(group["paired_lower"].gt(0.0).sum()),
                    "negative": int(group["paired_upper"].lt(0.0).sum()),
                }
            )
        emit(pd.DataFrame(paired_rows), out_dir, f"supp_{survey}_paired")

    # Crossed estimate and width decomposition (Table 11)
    decomp_rows = []
    for survey, df in (("ACS", acs_primary), ("BRFSS", brfss_ok)):
        changed = df[df["u_iid_status"].ne(df["w_iid_status"])]
        hu = (changed["u_iid_upper"] - changed["u_iid_lower"]) / 2.0
        hw = (changed["w_iid_upper"] - changed["w_iid_lower"]) / 2.0
        est_only = (
            classify_bounds(changed["w_iid_estimate"] - hu, changed["w_iid_estimate"] + hu, 0.05)
            == changed["w_iid_status"].to_numpy()
        )
        wid_only = (
            classify_bounds(changed["u_iid_estimate"] - hw, changed["u_iid_estimate"] + hw, 0.05)
            == changed["w_iid_status"].to_numpy()
        )
        decomp_rows.append(
            {
                "survey": survey,
                "total": int(len(changed)),
                "estimate_only": int((est_only & ~wid_only).sum()),
                "width_only": int((~est_only & wid_only).sum()),
                "either_alone": int((est_only & wid_only).sum()),
                "both_needed": int((~est_only & ~wid_only).sum()),
            }
        )
    emit(pd.DataFrame(decomp_rows), out_dir, "supp_crossed_decomposition")

    # BRFSS depth (Table 15)
    depth_rows = []
    for depth, group in brfss_ok.groupby("depth", sort=True):
        depth_rows.append(
            {
                "depth": int(depth),
                "cells": int(len(group)),
                "median_change_pp": float(100.0 * group["paired_estimate"].abs().median()),
                "median_group_neff": float(group["effective_n_group"].median()),
                "median_paired_se_pp": float(100.0 * group["paired_se"].median()),
                "paired_evidence_pct": float(100.0 * as_bool(group["paired_evidence"]).mean()),
            }
        )
    emit(pd.DataFrame(depth_rows), out_dir, "supp_brfss_depth")

    # Audit priority rankings (Table 22)
    prio_detail = []
    for survey, df in (("ACS", acs_primary), ("BRFSS", brfss_ok)):
        for (task, state), group in df.groupby(["task", "state"], sort=True):
            u_abs = group["u_iid_estimate"].abs().to_numpy(dtype=float)
            w_abs = group["w_iid_estimate"].abs().to_numpy(dtype=float)
            u_rank = np.argsort(-u_abs, kind="stable")
            w_rank = np.argsort(-w_abs, kind="stable")
            rec: dict[str, object] = {
                "survey": survey,
                "task": task,
                "state": state,
                "spearman": float(spearmanr(u_abs, w_abs).statistic),
            }
            for k in (3, 5, 10):
                su = set(u_rank[:k])
                sw = set(w_rank[:k])
                rec[f"top{k}_replaced"] = int(k - len(su & sw))
                rec[f"top{k}_jaccard"] = float(len(su & sw) / len(su | sw))
            prio_detail.append(rec)
    prio_df = pd.DataFrame(prio_detail)
    prio_summary = (
        prio_df.groupby("survey", sort=True)
        .agg(
            audits=("state", "size"),
            top3_changed=("top3_replaced", lambda s: int((s > 0).sum())),
            top5_changed=("top5_replaced", lambda s: int((s > 0).sum())),
            top10_changed=("top10_replaced", lambda s: int((s > 0).sum())),
            max_top5_replaced=("top5_replaced", "max"),
            median_top5_jaccard=("top5_jaccard", "median"),
            median_spearman=("spearman", "median"),
        )
        .reset_index()
    )
    emit(prio_summary, out_dir, "supp_priority_rankings")

    # Optional supplementary cell-level extensions (if present in cells_dir)
    extra_path = cells_dir / "extra_models_cells.csv"
    if extra_path.is_file():
        extra = pd.read_csv(extra_path)
        extra_ok = extra[as_bool(extra["assessable"])]
        rows = [
            summarize_cells(group, survey=survey, classifier=clf)
            for (survey, clf), group in extra_ok.groupby(["survey", "classifier"], sort=True)
        ]
        emit(pd.DataFrame(rows), out_dir, "supp_extra_models")

    t_path = cells_dir / "student_t_cells.csv"
    if t_path.is_file():
        t_df = pd.read_csv(t_path)
        t_ok = t_df[as_bool(t_df["assessable"])]
        rows = [
            summarize_cells(group, survey=survey, thresholds=thr)
            for (survey, thr), group in t_ok.groupby(["survey", "thresholds"], sort=True)
        ]
        emit(pd.DataFrame(rows), out_dir, "supp_student_t")

    ratio_path = cells_dir / "ratio_cells.csv"
    if ratio_path.is_file():
        ratio_df = pd.read_csv(ratio_path)
        ratio_ok = ratio_df[as_bool(ratio_df["assessable"])]
        rows = [
            summarize_cells(group, survey=survey)
            for survey, group in ratio_ok.groupby("survey", sort=True)
        ]
        emit(pd.DataFrame(rows), out_dir, "supp_ratio_disparities")

    race_path = cells_dir / "detailed_race_cells.csv"
    if race_path.is_file():
        race_df = pd.read_csv(race_path)
        rows = []
        for label, part in (
            ("Detailed (RAC1P)", race_df[race_df["group"].ne("nonwhite")]),
            ("Binary nonwhite", race_df[race_df["group"].eq("nonwhite")]),
        ):
            ok = part[as_bool(part["assessable"])]
            row = summarize_cells(ok, race_grouping=label)
            row["candidates"] = int(len(part))
            row["weighting_pct"] = float(100.0 * row["weighting_changes"] / row["cells"])
            row["covariance_pct"] = float(100.0 * row["covariance_changes"] / row["cells"])
            rows.append(row)
        emit(pd.DataFrame(rows), out_dir, "supp_detailed_race")

    val_path = cells_dir / "selection_validation_scores.csv"
    sel_test_path = cells_dir / "selection_test_cells.csv"
    if val_path.is_file() and sel_test_path.is_file():
        _, summary = evaluate_selected_models(
            pd.read_csv(val_path), pd.read_csv(sel_test_path)
        )
        emit(summary, out_dir, "supp_model_selection")

    recs_path = cells_dir / "recs_cells.csv"
    if recs_path.is_file():
        recs_df = pd.read_csv(
            recs_path, dtype={"raw_group": "Int64", "raw_complement": "Int64"}
        )
        recs_ok = recs_df[as_bool(recs_df["assessable"])]
        rows = [
            summarize_cells(group, region=region)
            for region, group in list(recs_ok.groupby("region", sort=True))
            + [("All regions", recs_ok)]
        ]
        err = recs_ok[recs_ok.endpoint.eq("ERR")]
        sizes = (err.raw_group + err.raw_complement).groupby(err.region).first()
        sizes.loc["All regions"] = sizes.sum()
        for row in rows:
            row["audit_n"] = sizes[row["region"]]
        emit(pd.DataFrame(rows), out_dir, "supp_recs_regions")

    # Supplementary Figures 1, 2, 3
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
    for survey, df, order, colors, filename in (
        ("ACS", acs_primary, ACS_TASKS, ACS_COLORS, "tolerance_stability.pdf"),
        ("BRFSS", brfss_ok, BRFSS_TASKS, BRFSS_COLORS, "brfss_tolerance_stability.pdf"),
    ):
        tol_rows = []
        for (task, state), group in df.groupby(["task", "state"], sort=True):
            for tau in (0.01, 0.025, 0.05, 0.075, 0.10):
                u_s = classify_bounds(group["u_iid_lower"], group["u_iid_upper"], tau)
                w_s = classify_bounds(group["w_iid_lower"], group["w_iid_upper"], tau)
                tol_rows.append(
                    {
                        "task": task,
                        "state": state,
                        "tau": tau,
                        "changed_pct": float(100.0 * np.mean(u_s != w_s)),
                    }
                )
        tol_df = pd.DataFrame(tol_rows)
        fig, axes = plt.subplots(
            len(order), 1, figsize=(3.25, 1.12 * len(order)), sharex=True, squeeze=False
        )
        for ax, task in zip(axes[:, 0], order):
            sub = tol_df[tol_df["task"].eq(task)]
            for _, st_df in sub.groupby("state"):
                ax.plot(100.0 * st_df["tau"], st_df["changed_pct"], color="#BBBBBB", lw=0.6)
            med = sub.groupby("tau")["changed_pct"].median()
            ax.plot(100.0 * med.index, med.to_numpy(), marker="o", ms=3, color=colors[task])
            ax.set_title(task, loc="left", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1, 0].set_xticks([1, 2.5, 5, 7.5, 10], ["1", "2.5", "5", "7.5", "10"])
        axes[-1, 0].set_xlabel("Tolerance (percentage points)")
        fig.supylabel("Cells with changed status (%)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / filename)
        plt.close(fig)

    # Supplement Figure 1: BRFSS disparity shifts
    fig, ax = plt.subplots(figsize=(3.25, 1.8))
    rng = np.random.default_rng(20260720)
    b_rows = [(task, ep) for task in BRFSS_TASKS for ep in ("ERR", "FPR", "FNR")]
    for pos, (task, ep) in zip(range(len(b_rows), 0, -1), b_rows):
        sub = brfss_ok[brfss_ok["task"].eq(task) & brfss_ok["endpoint"].eq(ep)]
        evidence = as_bool(sub["paired_evidence"]).to_numpy()
        x = 100.0 * sub["paired_estimate"].to_numpy(dtype=float)
        y = pos + rng.uniform(-0.18, 0.18, len(sub))
        ax.scatter(x[~evidence], y[~evidence], s=7, color="#888888", alpha=0.4, linewidths=0)
        ax.scatter(x[evidence], y[evidence], s=12, color=BRFSS_COLORS[task], linewidths=0)
    ax.set(
        yticks=list(range(len(b_rows), 0, -1)),
        yticklabels=[f"{BRFSS_SHORT[t]}  {ep}" for t, ep in b_rows],
        xlim=(-15.0, 15.0),
        xlabel="W-IID minus U-IID disparity (pp)",
    )
    ax.axvline(0.0, ls="--", color="#555555", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "brfss_point_shift_ranges.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, default=Path("cell_outputs"))
    parser.add_argument("--output", type=Path, default=Path("report/supplement"))
    parser.add_argument("--acs-data", type=Path, help="ACS raw data for Tables 3 and 4")
    parser.add_argument("--brfss-data", type=Path, help="BRFSS raw data for Tables 5, 6 and 14")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    acs_all = pd.read_csv(args.cells / "acs_cells.csv")
    brfss_all = pd.read_csv(args.cells / "brfss_cells.csv")
    primary = acs_all[
        acs_all.classifier.eq("logistic") & acs_all.training_weight.eq("unit")
        & as_bool(acs_all.assessable)
    ]
    brfss_ok = brfss_all[as_bool(brfss_all.assessable)]
    build_supplement_from_cells(acs_all, brfss_all, primary, brfss_ok, args.cells, args.output)
    survey_context(args.acs_data, args.brfss_data, primary, brfss_ok, args.output)


if __name__ == "__main__":
    main()
