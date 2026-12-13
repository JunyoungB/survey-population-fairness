"""Validation minimax disparity model selection (Supplement Section D.9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from main_code import acs, brfss
from main_code.core import audit_family, conjunctions


SPLIT_SEED = 20261027
VALIDATION_FRACTION = 0.2
ACCURACY_MARGIN = 0.01
ARMS = (
    ("logistic", "unit"),
    ("logistic", "person"),
    ("forest", "unit"),
    ("forest", "person"),
)


def arm_name(classifier: str, training_weight: str) -> str:
    family = "random_forest" if classifier == "forest" else classifier
    suffix = "weighted" if training_weight == "person" else "unweighted"
    return f"{family}_{suffix}"


def group_validation_mask(groups: np.ndarray) -> np.ndarray:
    """Create a deterministic 80/20 group-disjoint train/validation split."""
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_FRACTION,
        random_state=SPLIT_SEED,
    )
    _, val_idx = next(splitter.split(np.zeros(len(groups)), groups=groups))
    mask = np.zeros(len(groups), dtype=bool)
    mask[val_idx] = True
    return mask


def select_minimax_models(validation_scores: pd.DataFrame) -> pd.DataFrame:
    """Select the minimax-disparity model within 1 pp of best weighted validation accuracy."""
    rows: list[dict[str, object]] = []
    for (survey, task, state), group in validation_scores.groupby(
        ["survey", "task", "state"], sort=True
    ):
        cutoff = float(group["weighted_error"].min()) + ACCURACY_MARGIN + 1e-12
        eligible = group[group["weighted_error"] <= cutoff]
        record: dict[str, object] = {
            "survey": survey,
            "task": task,
            "state": state,
            "weighted_error_cutoff": cutoff,
        }
        for view in ("U", "W", "D"):
            ranked = eligible[eligible["view"].eq(view)].sort_values(
                ["max_abs_gap", "weighted_error", "model_arm"]
            )
            record[f"{view}_choice"] = str(ranked.iloc[0]["model_arm"])
        rows.append(record)
    return pd.DataFrame(rows)


def evaluate_selected_models(
    validation_scores: pd.DataFrame,
    test_cells: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit validation-selected models on held-out test cells and summarize by survey."""
    choices = select_minimax_models(validation_scores)
    detail_rows: list[dict[str, object]] = []

    for row in choices.to_dict("records"):
        sub = test_cells[
            test_cells["survey"].eq(row["survey"])
            & test_cells["task"].eq(row["task"])
            & test_cells["state"].eq(row["state"])
            & test_cells["assessable"].astype(bool)
        ]
        u_df = sub[sub["model_arm"].eq(row["U_choice"])].set_index(["endpoint", "group"])
        w_df = sub[sub["model_arm"].eq(row["W_choice"])].set_index(["endpoint", "group"])
        shared = u_df.index.intersection(w_df.index)
        u_df = u_df.loc[shared]
        w_df = w_df.loc[shared]

        u_choice = str(row["U_choice"])
        w_choice = str(row["W_choice"])
        detail_rows.append(
            {
                **row,
                "cells": int(len(shared)),
                "choice_changed": u_choice != w_choice,
                "family_switch": u_choice.startswith("random_forest")
                != w_choice.startswith("random_forest"),
                "weighting_status_changes": int(
                    u_df["u_iid_status"].ne(w_df["w_iid_status"]).sum()
                ),
                "covariance_status_changes": int(
                    w_df["w_iid_status"].ne(w_df["w_design_status"]).sum()
                ),
            }
        )

    detailed = pd.DataFrame(detail_rows)
    summary = (
        detailed.groupby("survey", sort=True)
        .agg(
            settings=("state", "size"),
            choice_changed=("choice_changed", "sum"),
            lr_vs_rf_switch=("family_switch", "sum"),
            weighting_changes=("weighting_status_changes", "sum"),
            covariance_changes=("covariance_status_changes", "sum"),
        )
        .reset_index()
    )
    return detailed, summary


def run_selection_study(
    acs_dir: Path | None,
    brfss_dir: Path | None,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run validation minimax LR/RF model selection from ACS and/or BRFSS raw data."""
    score_rows: list[dict[str, object]] = []
    test_frames: list[pd.DataFrame] = []

    if acs_dir is not None:
        for state in acs.STATES:
            raw21 = acs.read_state_year(acs_dir, 2021, state)
            raw22 = acs.read_state_year(acs_dir, 2022, state)
            raw21["is_val"] = group_validation_mask(raw21["SERIALNO"].to_numpy())

            for task in acs.TASKS:
                data21 = acs.prepare(raw21, task)
                data22 = acs.prepare(raw22, task)
                train = data21.loc[~data21["is_val"]].reset_index(drop=True)
                val = data21.loc[data21["is_val"]].reset_index(drop=True)
                groups = acs.task_groups(task)

                val_y = val["label"].to_numpy(dtype="int8")
                val_w = val["PWGTP"].to_numpy(dtype=float)
                val_rep = val.loc[:, list(acs.REPLICATES)].to_numpy(dtype=float)
                val_axes = acs.audit_axes(val)

                test_y = data22["label"].to_numpy(dtype="int8")
                test_w = data22["PWGTP"].to_numpy(dtype=float)
                test_rep = data22.loc[:, list(acs.REPLICATES)].to_numpy(dtype=float)
                test_axes = acs.audit_axes(data22)

                for family, training_weight in ARMS:
                    arm = arm_name(family, training_weight)
                    transform = acs.preprocessing(task)
                    x_tr = transform.fit_transform(train.loc[:, list(task.features)])
                    x_val = transform.transform(val.loc[:, list(task.features)])
                    x_te = transform.transform(data22.loc[:, list(task.features)])
                    clf = acs.make_classifier(family)
                    fit_kwargs: dict[str, object] = {}
                    if training_weight == "person":
                        w_tr = train["PWGTP"].to_numpy(dtype=float)
                        fit_kwargs["sample_weight"] = w_tr / w_tr.mean()
                    clf.fit(x_tr, train["label"].to_numpy(dtype="int8"), **fit_kwargs)

                    val_pred = (clf.predict_proba(x_val)[:, 1] >= 0.5).astype("int8")
                    test_pred = (clf.predict_proba(x_te)[:, 1] >= 0.5).astype("int8")

                    val_cells = audit_family(
                        val_y, val_pred, val_w, val_axes, groups, replicate_weights=val_rep
                    )
                    val_ok = val_cells[val_cells["assessable"].astype(bool)]
                    w_err = float(np.average(val_pred != val_y, weights=val_w))
                    for view, col in (
                        ("U", "u_iid_estimate"),
                        ("W", "w_iid_estimate"),
                        ("D", "w_design_estimate"),
                    ):
                        score_rows.append(
                            {
                                "survey": "ACS",
                                "task": task.name,
                                "state": state,
                                "model_arm": arm,
                                "view": view,
                                "cells": int(len(val_ok)),
                                "max_abs_gap": float(val_ok[col].abs().max()),
                                "weighted_error": w_err,
                            }
                        )

                    tc = audit_family(
                        test_y, test_pred, test_w, test_axes, groups, replicate_weights=test_rep
                    )
                    tc.insert(0, "model_arm", arm)
                    tc.insert(0, "state", state)
                    tc.insert(0, "task", task.name)
                    tc.insert(0, "survey", "ACS")
                    test_frames.append(tc)

    if brfss_dir is not None:
        raw23 = brfss.read_xpt(brfss_dir / "LLCP2023.XPT")
        raw24 = brfss.read_xpt(brfss_dir / "LLCP2024.XPT")
        groups = conjunctions(brfss.AXES)

        for state_code, state in brfss.STATES.items():
            st23 = raw23.loc[raw23["_STATE"].eq(state_code)].reset_index(drop=True)
            st24 = raw24.loc[raw24["_STATE"].eq(state_code)].reset_index(drop=True)
            psu_keys = pd.MultiIndex.from_frame(st23[["_STSTR", "_PSU"]]).factorize(
                sort=True
            )[0]
            val_mask = group_validation_mask(psu_keys)

            for task in brfss.TASKS:
                feat23, y23, elig23 = brfss.task_data(st23, task)
                feat24, y24, elig24 = brfss.task_data(st24, task)
                tr_mask = elig23 & (~val_mask)
                va_mask = elig23 & val_mask
                w23 = st23["_LLCPWT"].to_numpy(dtype=float)
                w24 = st24["_LLCPWT"].to_numpy(dtype=float)

                for family, training_weight in ARMS:
                    arm = arm_name(family, training_weight)
                    transform = brfss.preprocessing()
                    x_tr = transform.fit_transform(feat23.loc[tr_mask])
                    x_va = transform.transform(feat23.loc[va_mask])
                    x_te = transform.transform(feat24)
                    clf = brfss.make_brfss_classifier(family)
                    fit_kwargs = {}
                    if training_weight == "person":
                        fit_kwargs["sample_weight"] = w23[tr_mask] / w23[tr_mask].mean()
                    clf.fit(x_tr, y23[tr_mask], **fit_kwargs)

                    val_pred_full = np.zeros(len(st23), dtype="int8")
                    val_pred_full[va_mask] = (
                        clf.predict_proba(x_va)[:, 1] >= 0.5
                    ).astype("int8")
                    test_pred = (clf.predict_proba(x_te)[:, 1] >= 0.5).astype("int8")

                    val_cells = audit_family(
                        y23,
                        val_pred_full,
                        w23,
                        brfss.audit_axes(st23),
                        groups,
                        strata=st23["_STSTR"].to_numpy(),
                        psu=st23["_PSU"].to_numpy(),
                        eligible=va_mask,
                    )
                    val_ok = val_cells[val_cells["assessable"].astype(bool)]
                    w_err = float(
                        np.average(val_pred_full[va_mask] != y23[va_mask], weights=w23[va_mask])
                    )
                    for view, col in (
                        ("U", "u_iid_estimate"),
                        ("W", "w_iid_estimate"),
                        ("D", "w_design_estimate"),
                    ):
                        score_rows.append(
                            {
                                "survey": "BRFSS",
                                "task": task.name,
                                "state": state,
                                "model_arm": arm,
                                "view": view,
                                "cells": int(len(val_ok)),
                                "max_abs_gap": float(val_ok[col].abs().max()),
                                "weighted_error": w_err,
                            }
                        )

                    tc = audit_family(
                        y24,
                        test_pred,
                        w24,
                        brfss.audit_axes(st24),
                        groups,
                        strata=st24["_STSTR"].to_numpy(),
                        psu=st24["_PSU"].to_numpy(),
                        eligible=elig24,
                    )
                    tc.insert(0, "model_arm", arm)
                    tc.insert(0, "state", state)
                    tc.insert(0, "task", task.name)
                    tc.insert(0, "survey", "BRFSS")
                    test_frames.append(tc)

    scores_df = pd.DataFrame(score_rows)
    tests_df = pd.concat(test_frames, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(output_dir / "selection_validation_scores.csv", index=False)
    tests_df.to_csv(output_dir / "selection_test_cells.csv", index=False)
    return scores_df, tests_df
