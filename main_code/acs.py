"""ACS 2021/2022 PUMS tasks, model fitting, and replicate-weight audits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .core import audit_family, conjunctions


STATES = {"CT": "09", "IN": "18", "MO": "29", "TN": "47", "WI": "55"}
REPLICATES = tuple(f"PWGTP{i}" for i in range(1, 81))
AXES = ("female", "nonwhite", "Hispanic", "young")

RELATIONSHIP_MAP = {
    20: 0, 21: 1, 22: 13, 23: 1, 24: 13, 25: 2, 26: 3, 27: 4,
    28: 5, 29: 6, 30: 7, 31: 8, 32: 9, 33: 10, 34: 12, 35: 14,
    36: 15, 37: 16, 38: 17,
}

RAW_COLUMNS = sorted(
    {
        "AGEP", "SCHL", "MAR", "RELSHIPP", "DIS", "ESP", "CIT", "MIG",
        "MIL", "ANC", "NATIVITY", "DEAR", "DEYE", "DREM", "SEX", "RAC1P",
        "HISP", "GCL", "COW", "ESR", "WKHP", "JWMNP", "PINCP", "PUBCOV",
        "ST", "FER", "OCCP", "POBP", "PWGTP", "SERIALNO", *REPLICATES,
    }
)


@dataclass(frozen=True)
class Task:
    name: str
    features: tuple[str, ...]
    numeric: tuple[str, ...]


TASKS = (
    Task(
        "Employment",
        (
            "AGEP", "SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG",
            "MIL", "ANC", "NATIVITY", "DEAR", "DEYE", "DREM", "SEX", "RAC1P",
        ),
        ("AGEP",),
    ),
    Task(
        "Income",
        ("AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"),
        ("AGEP", "WKHP"),
    ),
    Task(
        "Mobility",
        (
            "AGEP", "SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIL",
            "ANC", "NATIVITY", "RELP", "DEAR", "DEYE", "DREM", "RAC1P",
            "GCL", "COW", "ESR", "WKHP", "JWMNP", "PINCP",
        ),
        ("AGEP", "WKHP", "JWMNP", "PINCP"),
    ),
    Task(
        "Public Coverage",
        (
            "AGEP", "SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG",
            "MIL", "ANC", "NATIVITY", "DEAR", "DEYE", "DREM", "PINCP",
            "ESR", "ST", "FER", "RAC1P",
        ),
        ("AGEP", "PINCP"),
    ),
)


def prepare(raw: pd.DataFrame, task: Task) -> pd.DataFrame:
    """Filter eligible ACS records and construct binary labels for a task."""
    frame = raw.copy()
    if "RELP" in task.features:
        frame["RELP"] = pd.to_numeric(frame["RELSHIPP"]).map(RELATIONSHIP_MAP)
    if task.name == "Income":
        frame = frame[
            (frame["AGEP"] > 16)
            & (frame["PINCP"] > 100)
            & (frame["WKHP"] > 0)
            & (frame["PWGTP"] >= 1)
        ].copy()
        frame["label"] = frame["PINCP"].gt(50000).astype("int8")
    elif task.name == "Employment":
        frame["label"] = frame["ESR"].eq(1).astype("int8")
    elif task.name == "Mobility":
        frame = frame[frame["AGEP"].between(19, 34)].copy()
        frame["label"] = frame["MIG"].eq(1).astype("int8")
    elif task.name == "Public Coverage":
        frame = frame[(frame["AGEP"] < 65) & (frame["PINCP"] <= 30000)].copy()
        frame["label"] = frame["PUBCOV"].eq(1).astype("int8")
    else:
        raise ValueError(f"Unknown ACS task: {task.name}")
    return frame.reset_index(drop=True)


def preprocessing(task: Task) -> ColumnTransformer:
    """Fit-on-train numeric imputation/scaling and categorical one-hot encoding."""
    categorical = [name for name in task.features if name not in task.numeric]
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(task.numeric),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant",
                                fill_value=-999999.0,
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=True,
                                dtype=np.float64,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ]
    )


def make_classifier(family: str):
    """Instantiate a classifier matching the manuscript and supplement settings."""
    if family == "logistic":
        return LogisticRegression(
            C=1.0,
            solver="newton-cholesky",
            tol=1e-8,
            max_iter=100,
            random_state=1701,
        )
    if family == "forest":
        return RandomForestClassifier(
            n_estimators=500,
            criterion="gini",
            max_features="sqrt",
            min_samples_leaf=20,
            bootstrap=True,
            random_state=1702,
            n_jobs=8,
        )
    raise ValueError(f"Unsupported classifier family: {family}")


def fit_and_predict(
    task: Task,
    train: pd.DataFrame,
    audit: pd.DataFrame,
    family: str,
    training_weight: str = "unit",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a classifier on 2021 training data and predict on 2022 audit data."""
    transform = preprocessing(task)
    x_train = transform.fit_transform(train.loc[:, list(task.features)])
    x_audit = transform.transform(audit.loc[:, list(task.features)])
    clf = make_classifier(family)
    fit_kwargs: dict[str, object] = {}
    if training_weight == "person":
        weights = train["PWGTP"].to_numpy(dtype=float)
        fit_kwargs["sample_weight"] = weights / weights.mean()
    clf.fit(x_train, train["label"].to_numpy(dtype="int8"), **fit_kwargs)
    scores = clf.predict_proba(x_audit)[:, 1]
    predictions = (scores >= 0.5).astype("int8")
    return scores, predictions


def audit_axes(audit: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build the four binary demographic indicators used in the ACS audit."""
    return {
        "female": audit["SEX"].eq(2).to_numpy(),
        "nonwhite": audit["RAC1P"].ne(1).to_numpy(),
        "Hispanic": audit["HISP"].ne(1).to_numpy(),
        "young": audit["AGEP"].between(16, 34).to_numpy(),
    }


def task_groups(task: Task) -> list[tuple[str, tuple[str, ...]]]:
    """Return the 15 groups for E/I/P and 7 groups for Mobility."""
    names = AXES if task.name != "Mobility" else AXES[:3]
    return conjunctions(names)


def read_state_year(data_dir: Path, year: int, state: str) -> pd.DataFrame:
    """Load required ACS PUMS person columns for a state and year."""
    fips = STATES[state]
    return pd.read_csv(
        data_dir / str(year) / f"psam_p{fips}.csv",
        usecols=RAW_COLUMNS,
        dtype={"SERIALNO": str},
        low_memory=False,
    )


def run_main(data_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Run main-paper ACS audits (4 tasks x 5 states x LR/RF x unit/person)."""
    arms = (
        ("logistic", "unit"),
        ("logistic", "person"),
        ("forest", "unit"),
        ("forest", "person"),
    )
    results: list[pd.DataFrame] = []

    for state in STATES:
        train_raw = read_state_year(data_dir, 2021, state)
        audit_raw = read_state_year(data_dir, 2022, state)
        for task in TASKS:
            train = prepare(train_raw, task)
            audit = prepare(audit_raw, task)
            weights = audit["PWGTP"].to_numpy(dtype=float)
            replicates = audit.loc[:, list(REPLICATES)].to_numpy(dtype=float)
            axes = audit_axes(audit)
            groups = task_groups(task)

            for family, training_weight in arms:
                _, predictions = fit_and_predict(
                    task, train, audit, family, training_weight=training_weight
                )
                cells = audit_family(
                    audit["label"].to_numpy(dtype="int8"),
                    predictions,
                    weights,
                    axes,
                    groups,
                    replicate_weights=replicates,
                )
                cells.insert(0, "training_weight", training_weight)
                cells.insert(0, "classifier", family)
                cells.insert(0, "state", state)
                cells.insert(0, "task", task.name)
                results.append(cells)

    frame = pd.concat(results, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "acs_cells.csv", index=False)
    return frame
