"""RECS 2020/2024 cross-survey verification with 60 jackknife replicates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from main_code.core import audit_family, conjunctions


NUMERIC_FEATURES = ("HDD65", "CDD65", "BEDROOMS", "TOTROOMS", "NHSLDMEM", "HHAGE")
CATEGORICAL_FEATURES = (
    "TYPEHUQ",
    "YEAR_BUILT",
    "REGIONC",
    "KOWNRENT",
    "INCOME_BAND",
    "HOUSEHOLDER_RACE",
)
AXES = ("nonwhite", "young", "low income", "renter")
REPLICATES = tuple(f"NWEIGHT{i}" for i in range(1, 61))
JACKKNIFE_FACTOR = 59.0 / 60.0


def prepare(data: pd.DataFrame, year: int) -> pd.DataFrame:
    """Harmonize 2020 and 2024 public-use RECS microdata fields."""
    frame = data.copy()
    frame["REGIONC"] = frame["REGIONC"].str.title()
    if year == 2024:
        frame = frame.rename(
            columns={
                f"{col}_PUB": col
                for col in ("HHAGE", "BEDROOMS", "TOTROOMS", "NHSLDMEM")
            }
        )
    frame["YEAR_BUILT"] = frame["YEARMADERANGE"].clip(upper=8)
    frame["TOTROOMS"] = frame["TOTROOMS"].clip(upper=15)
    frame["NHSLDMEM"] = frame["NHSLDMEM"].clip(upper=7)
    limits = [5, 8, 11, 13, 15, 16] if year == 2020 else [3, 6, 9, 11, 13, 15]
    frame["INCOME_BAND"] = np.searchsorted(
        limits, frame["MONEYPY"].to_numpy(), side="left"
    )
    frame["LOW_INCOME"] = frame["MONEYPY"].le(8 if year == 2020 else 6)
    valid = (
        frame["SCALEB"].isin((0, 1, 2, 3))
        & frame["HHAGE"].between(18, 90)
        & frame["HOUSEHOLDER_RACE"].isin(range(1, 7))
        & frame["KOWNRENT"].isin((1, 2, 3))
        & frame["MONEYPY"].between(1, 16 if year == 2020 else 15)
        & frame["REGIONC"].isin(("Northeast", "Midwest", "South", "West"))
    )
    return frame.loc[valid].reset_index(drop=True)


def run_recs(train_csv: Path, audit_csv: Path, output_dir: Path) -> pd.DataFrame:
    """Fit logistic regression on RECS 2020 and audit the four 2024 Census regions."""
    train = prepare(pd.read_csv(train_csv, low_memory=False), 2020)
    audit = prepare(pd.read_csv(audit_csv, low_memory=False), 2024)

    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=20261028,
                ),
            ),
        ]
    )
    model.fit(train, train["SCALEB"].gt(0).astype("int8"))
    audit["prediction"] = (model.predict_proba(audit)[:, 1] >= 0.5).astype("int8")

    groups = conjunctions(AXES)
    results: list[pd.DataFrame] = []
    for region, region_frame in audit.groupby("REGIONC", sort=True):
        axes = {
            "nonwhite": region_frame["HOUSEHOLDER_RACE"].ne(1).to_numpy(),
            "young": region_frame["HHAGE"].between(18, 34).to_numpy(),
            "low income": region_frame["LOW_INCOME"].to_numpy(),
            "renter": region_frame["KOWNRENT"].eq(2).to_numpy(),
        }
        cells = audit_family(
            region_frame["SCALEB"].gt(0).to_numpy(dtype="int8"),
            region_frame["prediction"].to_numpy(dtype="int8"),
            region_frame["NWEIGHT"].to_numpy(dtype=float),
            axes,
            groups,
            replicate_weights=region_frame.loc[:, list(REPLICATES)].to_numpy(dtype=float),
            replicate_factor=JACKKNIFE_FACTOR,
        )
        cells.insert(0, "region", region)
        cells.insert(0, "survey", "RECS")
        results.append(cells)

    frame = pd.concat(results, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "recs_cells.csv", index=False)
    return frame
