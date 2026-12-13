"""Additional model families, intervals, and subgroup definitions (D.3-D.6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neural_network import MLPClassifier

from main_code import acs, brfss
from main_code.core import audit_family, conjunctions
from .intervals import log_ratio_audit, t_intervals


def additional_model(family: str):
    if family == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=4,
            random_state=1705,
        )
    if family == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=512,
            learning_rate_init=0.001,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            tol=1e-4,
            random_state=1704,
        )
    raise ValueError(f"Unsupported classifier family: {family}")


def predictions(transform, train, labels, audit):
    """Fit the two classifiers to the same preprocessed records."""
    x_train = transform.fit_transform(train)
    x_audit = transform.transform(audit)
    for family in ("xgboost", "mlp"):
        def encode(x):
            if family == "xgboost":
                return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float32)
            return x

        model = additional_model(family)
        model.fit(encode(x_train), labels)
        yield family, (model.predict_proba(encode(x_audit))[:, 1] >= 0.5).astype("int8")


def design_df(state_frame: pd.DataFrame) -> int:
    """Design degrees of freedom: released PSU count minus stratum count."""
    n_psus = int(state_frame[["_STSTR", "_PSU"]].drop_duplicates().shape[0])
    n_strata = int(state_frame["_STSTR"].nunique())
    return n_psus - n_strata


def run_acs(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Run ACS supplementary audits: D.3 (XGB/MLP), D.4 (Student-t), D.5 (ratio), D.6 (race)."""
    extra_rows: list[pd.DataFrame] = []
    t_rows: list[pd.DataFrame] = []
    ratio_rows: list[pd.DataFrame] = []
    race_rows: list[pd.DataFrame] = []

    race_specs = [(f"RAC1P_{k}", (f"RAC1P_{k}",)) for k in range(1, 10)] + [
        ("nonwhite", ("nonwhite",))
    ]

    for state in acs.STATES:
        train_raw = acs.read_state_year(data_dir, 2021, state)
        audit_raw = acs.read_state_year(data_dir, 2022, state)
        for task in acs.TASKS:
            train = acs.prepare(train_raw, task)
            audit = acs.prepare(audit_raw, task)
            labels = audit["label"].to_numpy(dtype="int8")
            weights = audit["PWGTP"].to_numpy(dtype=float)
            replicates = audit.loc[:, list(acs.REPLICATES)].to_numpy(dtype=float)
            axes = acs.audit_axes(audit)
            groups = acs.task_groups(task)
            family_size = len(groups) * 3

            # Primary unweighted logistic regression for D.4, D.5, D.6
            _, lr_preds = acs.fit_and_predict(task, train, audit, "logistic", "unit")

            lr_cells = audit_family(
                labels, lr_preds, weights, axes, groups, replicate_weights=replicates
            )
            t_cells = t_intervals(lr_cells, 79)
            t_cells.insert(0, "thresholds", "standard")
            t_cells.insert(0, "state", state)
            t_cells.insert(0, "task", task.name)
            t_cells.insert(0, "survey", "ACS")
            t_rows.append(t_cells)

            r_cells = log_ratio_audit(
                labels,
                lr_preds,
                weights,
                axes,
                groups,
                family_size=family_size,
                replicate_weights=replicates,
            )
            r_cells.insert(0, "state", state)
            r_cells.insert(0, "task", task.name)
            r_cells.insert(0, "survey", "ACS")
            ratio_rows.append(r_cells)

            race_axes = {
                f"RAC1P_{k}": audit["RAC1P"].eq(k).to_numpy() for k in range(1, 10)
            }
            race_axes["nonwhite"] = audit["RAC1P"].ne(1).to_numpy()
            rc_cells = audit_family(
                labels,
                lr_preds,
                weights,
                race_axes,
                race_specs,
                replicate_weights=replicates,
            )
            rc_cells.insert(0, "state", state)
            rc_cells.insert(0, "task", task.name)
            race_rows.append(rc_cells)

            # Additional classifier families (D.3): unweighted XGBoost and MLP
            for family, preds in predictions(
                acs.preprocessing(task), train[list(task.features)],
                train["label"].to_numpy(dtype="int8"), audit[list(task.features)],
            ):
                ex = audit_family(
                    labels, preds, weights, axes, groups, replicate_weights=replicates
                )
                ex.insert(0, "training_weight", "unit")
                ex.insert(0, "classifier", family)
                ex.insert(0, "state", state)
                ex.insert(0, "task", task.name)
                ex.insert(0, "survey", "ACS")
                extra_rows.append(ex)

    outputs = {
        "extra_models_cells": pd.concat(extra_rows, ignore_index=True),
        "student_t_cells": pd.concat(t_rows, ignore_index=True),
        "ratio_cells": pd.concat(ratio_rows, ignore_index=True),
        "detailed_race_cells": pd.concat(race_rows, ignore_index=True),
    }
    return outputs


def run_brfss(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Run BRFSS supplementary audits: D.3 (XGB/MLP), D.4 (Student-t), D.5 (ratio)."""
    train = brfss.read_xpt(data_dir / "LLCP2023.XPT")
    audit = brfss.read_xpt(data_dir / "LLCP2024.XPT")
    groups = conjunctions(brfss.AXES)
    family_size = len(groups) * 3

    extra_rows: list[pd.DataFrame] = []
    t_rows: list[pd.DataFrame] = []
    ratio_rows: list[pd.DataFrame] = []

    for task in brfss.TASKS:
        train_features, train_labels, train_eligible = brfss.task_data(train, task)
        audit_features, audit_labels, audit_eligible = brfss.task_data(audit, task)

        for state_code, state in brfss.STATES.items():
            train_mask = train["_STATE"].eq(state_code).to_numpy() & train_eligible
            audit_mask = audit["_STATE"].eq(state_code).to_numpy()
            state_frame = audit.loc[audit_mask].reset_index(drop=True)
            labels = audit_labels[audit_mask]
            eligible = audit_eligible[audit_mask]
            weights = state_frame["_LLCPWT"].to_numpy(dtype=float)
            strata = state_frame["_STSTR"].to_numpy()
            psu = state_frame["_PSU"].to_numpy()
            axes = brfss.audit_axes(state_frame)
            df = design_df(state_frame)

            _, lr_preds = brfss.fit_and_predict(
                train_features.loc[train_mask],
                train_labels[train_mask],
                audit_features.loc[audit_mask],
                family="logistic",
            )

            # D.4: Student-t at standard (100/50) and relaxed (50/25) thresholds
            for label, min_r, min_e in (("standard", 100, 50.0), ("relaxed_50_25", 50, 25.0)):
                base = audit_family(
                    labels,
                    lr_preds,
                    weights,
                    axes,
                    groups,
                    strata=strata,
                    psu=psu,
                    eligible=eligible,
                    min_rows=min_r,
                    min_effective_n=min_e,
                )
                tc = t_intervals(base, df)
                tc.insert(0, "thresholds", label)
                tc.insert(0, "state", state)
                tc.insert(0, "task", task.name)
                tc.insert(0, "survey", "BRFSS")
                t_rows.append(tc)

            # D.5: Log-ratio disparities
            rc = log_ratio_audit(
                labels,
                lr_preds,
                weights,
                axes,
                groups,
                family_size=family_size,
                strata=strata,
                psu=psu,
                eligible=eligible,
            )
            rc.insert(0, "state", state)
            rc.insert(0, "task", task.name)
            rc.insert(0, "survey", "BRFSS")
            ratio_rows.append(rc)

            # D.3: Additional classifier families (XGBoost and MLP)
            for family, preds in predictions(
                brfss.preprocessing(), train_features.loc[train_mask],
                train_labels[train_mask], audit_features.loc[audit_mask],
            ):
                ex = audit_family(
                    labels,
                    preds,
                    weights,
                    axes,
                    groups,
                    strata=strata,
                    psu=psu,
                    eligible=eligible,
                )
                ex.insert(0, "training_weight", "unit")
                ex.insert(0, "classifier", family)
                ex.insert(0, "state", state)
                ex.insert(0, "task", task.name)
                ex.insert(0, "survey", "BRFSS")
                extra_rows.append(ex)

    outputs = {
        "extra_models_cells": pd.concat(extra_rows, ignore_index=True),
        "student_t_cells": pd.concat(t_rows, ignore_index=True),
        "ratio_cells": pd.concat(ratio_rows, ignore_index=True),
    }
    return outputs
