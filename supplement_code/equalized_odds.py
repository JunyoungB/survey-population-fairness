"""Survey-weighted equalized-odds threshold postprocessing (Supplement Section D.10).

Extends Fairlearn 0.13's ThresholdOptimizer so that survey weights replace row
counts in both the per-group ROC constraints and the accuracy objective.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.postprocessing._interpolated_thresholder import InterpolatedThresholder
from fairlearn.postprocessing._threshold_operation import ThresholdOperation
from fairlearn.postprocessing._tradeoff_curve_utilities import (
    _filter_points_to_get_convex_hull,
    _interpolate_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.utils import Bunch

from main_code import brfss
from .selection import group_validation_mask


PREDICTION_SEED = 20261028
GRID_SIZE = 1000


def weighted_roc_hull(
    scores: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
) -> pd.DataFrame:
    """Compute the upper convex ROC hull under positive observation weights."""
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    labels = labels[order]
    weights = weights[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.cumsum(weights * labels)[ends]
    fp = np.cumsum(weights * (1 - labels))[ends]
    assert tp[-1] > 0.0 and fp[-1] > 0.0
    thresholds = np.r_[np.inf, (scores[ends[:-1]] + scores[ends[:-1] + 1]) / 2.0, -np.inf]
    points = pd.DataFrame(
        {
            "x": np.r_[0.0, fp / fp[-1]],
            "y": np.r_[0.0, tp / tp[-1]],
            "operation": [ThresholdOperation(">", float(v)) for v in thresholds],
        }
    )
    points = points.sort_values(["x", "y"]).reset_index(drop=True)
    return _filter_points_to_get_convex_hull(points)


class WeightedThresholdOptimizer(ThresholdOptimizer):
    """Equalized-odds threshold postprocessor supporting positive calibration weights."""

    def fit(self, X, y, *, sensitive_features, sample_weight=None, **kwargs):
        weights = (
            np.ones(len(y), dtype=float)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float)
        )
        assert weights.shape == (len(y),)
        assert np.isfinite(weights).all() and (weights > 0.0).all()
        assert self.constraints == "equalized_odds"
        assert self.objective == "accuracy_score"
        assert self.prefit and not self.flip
        self.calibration_weights_ = weights
        return super().fit(X, y, sensitive_features=sensitive_features, **kwargs)

    def _threshold_optimization_for_equalized_odds(
        self, sensitive_features, labels, scores
    ):
        y = np.asarray(labels).reshape(-1).astype(int)
        scores = np.asarray(scores).reshape(-1)
        groups = np.asarray(sensitive_features).reshape(-1)
        weights = self.calibration_weights_
        assert len(y) == len(scores) == len(groups) == len(weights)

        self._x_grid = np.linspace(0.0, 1.0, self.grid_size + 1)
        self._tradeoff_curve = {}
        for g in np.unique(groups):
            mask = groups == g
            hull = weighted_roc_hull(scores[mask], y[mask], weights[mask])
            self._tradeoff_curve[g] = _interpolate_curve(
                hull, "x", "y", "operation", self._x_grid
            )

        self._y_min = np.min(
            np.array([c.y.to_numpy() for c in self._tradeoff_curve.values()]), axis=0
        )
        positive = float(weights[y == 1].sum())
        negative = float(weights[y == 0].sum())
        objective = np.around(
            (negative * (1.0 - self._x_grid) + positive * self._y_min)
            / (negative + positive),
            15,
        )
        best = int(np.argmax(objective))
        self._x_best = self._x_grid[best]
        self._y_best = self._y_min[best]
        self.validation_objective_ = float(objective[best])

        interpolation = {}
        for g, curve in self._tradeoff_curve.items():
            row = curve.iloc[best]
            p_ignore = (
                0.0 if row.y == row.x else (row.y - self._y_best) / (row.y - row.x)
            )
            assert -1e-12 <= p_ignore <= 1.0 + 1e-12
            interpolation[g] = Bunch(
                p_ignore=float(np.clip(p_ignore, 0.0, 1.0)),
                prediction_constant=self._x_best,
                p0=row.p0,
                operation0=row.operation0,
                p1=row.p1,
                operation1=row.operation1,
            )
        return InterpolatedThresholder(
            self.estimator_,
            interpolation,
            prefit=True,
            predict_method=self._predict_method,
        ).fit(None, None)


def _eo_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    female: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    rates = {}
    for g in (0, 1):
        g_mask = female == g
        neg = g_mask & (labels == 0)
        pos = g_mask & (labels == 1)
        rates[f"FPR_{g}"] = float(np.average(predictions[neg] == 1, weights=weights[neg]))
        rates[f"FNR_{g}"] = float(np.average(predictions[pos] == 0, weights=weights[pos]))
    fpr_gap = abs(rates["FPR_1"] - rates["FPR_0"])
    fnr_gap = abs(rates["FNR_1"] - rates["FNR_0"])
    return {
        "equalized_odds_diff_pp": 100.0 * max(fpr_gap, fnr_gap),
        "accuracy_pct": 100.0 * float(np.average(predictions == labels, weights=weights)),
    }


def run_washington_mental_distress(
    brfss_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Reproduce Supplement Section D.10 on Washington Mental Distress."""
    task = [t for t in brfss.TASKS if t.name == "Mental Distress"][0]
    raw23 = brfss.read_xpt(brfss_dir / "LLCP2023.XPT")
    raw24 = brfss.read_xpt(brfss_dir / "LLCP2024.XPT")

    st23 = raw23.loc[raw23["_STATE"].eq(53)].reset_index(drop=True)
    st24 = raw24.loc[raw24["_STATE"].eq(53)].reset_index(drop=True)
    psu_keys = pd.MultiIndex.from_frame(st23[["_STSTR", "_PSU"]]).factorize(sort=True)[0]
    val_mask = group_validation_mask(psu_keys)

    feat23, y23, elig23 = brfss.task_data(st23, task)
    feat24, y24, elig24 = brfss.task_data(st24, task)
    tr_mask = elig23 & (~val_mask)
    va_mask = elig23 & val_mask

    model = make_pipeline(brfss.preprocessing(), brfss.make_brfss_classifier("logistic"))
    model.fit(feat23.loc[tr_mask], y23[tr_mask])
    x_va = feat23.loc[va_mask]
    # Preserve the survey row order for randomized predictions. Restrict only
    # the metrics to eligible respondents, as in the original audit.
    x_te = feat24

    va_sex = st23.loc[va_mask, "_SEX"].eq(2).to_numpy(dtype=int)
    va_w = st23.loc[va_mask, "_LLCPWT"].to_numpy(dtype=float)
    te_sex = st24["_SEX"].eq(2).to_numpy(dtype=int)
    te_y = y24[elig24]
    te_w = st24.loc[elig24, "_LLCPWT"].to_numpy(dtype=float)
    te_ones = np.ones(len(te_y), dtype=float)

    base_preds = (model.predict_proba(x_te)[:, 1] >= 0.5).astype(int)
    predictions_by_condition: dict[str, np.ndarray] = {"none": base_preds}

    for cond, cal_w in (("unweighted", None), ("weighted", va_w)):
        opt = WeightedThresholdOptimizer(
            estimator=model,
            constraints="equalized_odds",
            objective="accuracy_score",
            grid_size=GRID_SIZE,
            flip=False,
            prefit=True,
            predict_method="predict_proba",
        )
        opt.fit(x_va, y23[va_mask], sensitive_features=va_sex, sample_weight=cal_w)
        predictions_by_condition[cond] = opt.predict(
            x_te,
            sensitive_features=te_sex,
            random_state=PREDICTION_SEED,
        ).astype(int)

    rows: list[dict[str, object]] = []
    for cond, preds in predictions_by_condition.items():
        u_res = _eo_metrics(te_y, preds[elig24], te_sex[elig24], te_ones)
        w_res = _eo_metrics(te_y, preds[elig24], te_sex[elig24], te_w)
        rows.append(
            {
                "postprocessing": cond,
                "unweighted_eo_diff_pp": u_res["equalized_odds_diff_pp"],
                "weighted_eo_diff_pp": w_res["equalized_odds_diff_pp"],
                "unweighted_accuracy_pct": u_res["accuracy_pct"],
                "weighted_accuracy_pct": w_res["accuracy_pct"],
            }
        )

    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "equalized_odds_summary.csv", index=False)
    return result
