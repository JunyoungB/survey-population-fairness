"""BRFSS 2023/2024 tasks, model fitting, and strata/PSU survey covariance audits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .acs import make_classifier
from .core import audit_family, conjunctions


STATES = {6: "CA", 12: "FL", 17: "IL", 36: "NY", 48: "TX", 53: "WA"}
AXES = ("female", "minority", "young", "low education")

BASE_FEATURES = (
    "_RFHLTH", "_PHYS14D", "_TOTINDA", "_BMI5CAT", "_MICHD", "_DRDXAR2",
    "_SMOKER3", "DRNKANY6", "_INCOMG1", "_URBSTAT", "MARITAL", "RENTHOM1",
    "EMPLOY1", "CHECKUP1", "DEAF", "BLIND", "DECIDE", "DIFFWALK",
    "DIFFDRES", "DIFFALON", "SMOKE100", "ASTHMA3", "ADDEPEV3", "CHCKDNY2",
    "HAVARTH4", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "PNEUVAC4", "FLUSHOT7",
)

VALID_VALUES = {
    "_RFHLTH": (1, 2), "_PHYS14D": (1, 2, 3), "_TOTINDA": (1, 2),
    "_BMI5CAT": (1, 2, 3, 4), "_MICHD": (1, 2), "_DRDXAR2": (1, 2),
    "_SMOKER3": (1, 2, 3, 4), "DRNKANY6": (1, 2), "_INCOMG1": (1, 2, 3, 4, 5, 6, 7),
    "_URBSTAT": (1, 2), "MARITAL": (1, 2, 3, 4, 5, 6), "RENTHOM1": (1, 2, 3),
    "EMPLOY1": (1, 2, 3, 4, 5, 6, 7, 8), "CHECKUP1": (1, 2, 3, 4, 8),
    "DEAF": (1, 2), "BLIND": (1, 2), "DECIDE": (1, 2), "DIFFWALK": (1, 2),
    "DIFFDRES": (1, 2), "DIFFALON": (1, 2), "SMOKE100": (1, 2),
    "ASTHMA3": (1, 2), "ADDEPEV3": (1, 2), "CHCKDNY2": (1, 2),
    "HAVARTH4": (1, 2), "CVDINFR4": (1, 2), "CVDCRHD4": (1, 2),
    "CVDSTRK3": (1, 2), "PNEUVAC4": (1, 2), "FLUSHOT7": (1, 2),
    "DIABETE4": (1, 2, 3, 4), "_MENT14D": (1, 2, 3),
}


@dataclass(frozen=True)
class Task:
    name: str
    label: str
    positive: tuple[int, ...]
    negative: tuple[int, ...]
    extra_feature: str


TASKS = (
    Task("Diabetes", "DIABETE4", (1,), (3, 4), "_MENT14D"),
    Task("Mental Distress", "_MENT14D", (3,), (1, 2), "DIABETE4"),
)


def read_xpt(path: Path) -> pd.DataFrame:
    """Read required columns for the six audit states from a BRFSS XPT file."""
    required = list(
        dict.fromkeys(
            (
                "_STATE", "_PSU", "_STSTR", "_LLCPWT", "_SEX", "_RACEGR3",
                "_AGEG5YR", "_EDUCAG", *(task.label for task in TASKS),
                *BASE_FEATURES, *(task.extra_feature for task in TASKS),
            )
        )
    )
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_sas(
        path,
        format="xport",
        iterator=True,
        chunksize=50000,
        encoding="latin1",
    ):
        selected = chunk[chunk["_STATE"].isin(STATES)].loc[:, required]
        if len(selected):
            parts.append(selected)
    return pd.concat(parts, ignore_index=True)


def task_data(
    frame: pd.DataFrame,
    task: Task,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return cleaned feature frame, binary labels, and eligibility mask."""
    raw_label = pd.to_numeric(frame[task.label], errors="coerce").to_numpy()
    positive = np.isin(raw_label, task.positive)
    negative = np.isin(raw_label, task.negative)
    weights = frame["_LLCPWT"].to_numpy(dtype=float)
    eligible = (
        (positive | negative)
        & frame["_SEX"].isin((1, 2)).to_numpy()
        & frame["_RACEGR3"].isin((1, 2, 3, 4, 5)).to_numpy()
        & frame["_AGEG5YR"].isin(tuple(range(1, 14))).to_numpy()
        & frame["_EDUCAG"].isin((1, 2, 3, 4)).to_numpy()
        & np.isfinite(weights)
        & (weights > 0.0)
        & np.isfinite(frame["_STSTR"].to_numpy(dtype=float))
        & np.isfinite(frame["_PSU"].to_numpy(dtype=float))
    )
    labels = np.full(len(frame), -1, dtype="int8")
    labels[negative] = 0
    labels[positive] = 1

    feature_names = (*BASE_FEATURES, task.extra_feature)
    features = {}
    for name in feature_names:
        values = pd.to_numeric(frame[name], errors="coerce")
        features[name] = values.where(values.isin(VALID_VALUES[name]), np.nan)
    return pd.DataFrame(features, index=frame.index), labels, eligible


def preprocessing() -> Pipeline:
    """Most-frequent imputation and one-hot encoding fitted on training rows."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float64,
                ),
            ),
        ]
    )


def make_brfss_classifier(family: str):
    """Return a BRFSS classifier matching the manuscript and supplement settings."""
    if family == "logistic":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=20260717,
        )
    return make_classifier(family)


def fit_and_predict(
    train_features: pd.DataFrame,
    train_labels: np.ndarray,
    audit_features: pd.DataFrame,
    family: str = "logistic",
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a BRFSS classifier on 2023 training records and score 2024 records."""
    transform = preprocessing()
    x_train = transform.fit_transform(train_features)
    x_audit = transform.transform(audit_features)
    clf = make_brfss_classifier(family)
    fit_kwargs: dict[str, object] = {}
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float)
        fit_kwargs["sample_weight"] = w / w.mean()
    clf.fit(x_train, train_labels, **fit_kwargs)
    scores = clf.predict_proba(x_audit)[:, 1]
    predictions = (scores >= 0.5).astype("int8")
    return scores, predictions


def audit_axes(state_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Construct the four binary demographic indicators used in the BRFSS audit."""
    return {
        "female": state_frame["_SEX"].eq(2).to_numpy(),
        "minority": state_frame["_RACEGR3"].isin((2, 3, 4, 5)).to_numpy(),
        "young": state_frame["_AGEG5YR"].isin((1, 2, 3)).to_numpy(),
        "low education": state_frame["_EDUCAG"].isin((1, 2)).to_numpy(),
    }


def run_main(data_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Run main-paper BRFSS audits (2 tasks x 6 states, unweighted logistic)."""
    train = read_xpt(data_dir / "LLCP2023.XPT")
    audit = read_xpt(data_dir / "LLCP2024.XPT")
    groups = conjunctions(AXES)
    results: list[pd.DataFrame] = []

    for task in TASKS:
        train_features, train_labels, train_eligible = task_data(train, task)
        audit_features, audit_labels, audit_eligible = task_data(audit, task)

        for state_code, state in STATES.items():
            train_mask = train["_STATE"].eq(state_code).to_numpy() & train_eligible
            audit_mask = audit["_STATE"].eq(state_code).to_numpy()
            state_frame = audit.loc[audit_mask].reset_index(drop=True)
            _, predictions = fit_and_predict(
                train_features.loc[train_mask],
                train_labels[train_mask],
                audit_features.loc[audit_mask],
                family="logistic",
            )
            cells = audit_family(
                audit_labels[audit_mask],
                predictions,
                state_frame["_LLCPWT"].to_numpy(dtype=float),
                audit_axes(state_frame),
                groups,
                strata=state_frame["_STSTR"].to_numpy(),
                psu=state_frame["_PSU"].to_numpy(),
                eligible=audit_eligible[audit_mask],
            )
            cells.insert(0, "training_weight", "unit")
            cells.insert(0, "classifier", "logistic")
            cells.insert(0, "state", state)
            cells.insert(0, "task", task.name)
            results.append(cells)

    frame = pd.concat(results, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "brfss_cells.csv", index=False)
    return frame
