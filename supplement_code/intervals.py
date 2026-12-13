"""Student-t intervals and log-ratio disparities (D.4 and D.5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from main_code.core import (
    ALPHA, MIN_EFFECTIVE_N, MIN_ROWS, TOLERANCE, contrast_from_se, effective_n,
    endpoint_arrays, status_from_se, taylor_covariance,
)


def t_intervals(
    cells: pd.DataFrame,
    degrees_of_freedom: float | np.ndarray,
    *,
    alpha: float = ALPHA,
    tolerance: float = TOLERANCE,
) -> pd.DataFrame:
    """Recompute simultaneous intervals and audit statuses using Student-t critical values."""
    frame = cells.copy()
    critical = student_t.ppf(
        1.0 - alpha / (2.0 * frame["family_size"].to_numpy(dtype=float)),
        degrees_of_freedom,
    )
    for view in ("u_iid", "w_iid", "w_design", "paired"):
        est = frame[f"{view}_estimate"].to_numpy(dtype=float)
        se = frame[f"{view}_se"].to_numpy(dtype=float)
        lower = est - critical * se
        upper = est + critical * se
        frame[f"{view}_lower"] = lower
        frame[f"{view}_upper"] = upper
        if view == "paired":
            frame["paired_status"] = np.where(
                lower > 0.0,
                "positive",
                np.where(upper < 0.0, "negative", "indeterminate"),
            )
            frame["paired_evidence"] = (lower > 0.0) | (upper < 0.0)
        else:
            frame[f"{view}_status"] = np.where(
                (lower >= -tolerance) & (upper <= tolerance),
                "within_tolerance",
                np.where(
                    (upper < -tolerance) | (lower > tolerance),
                    "beyond_tolerance",
                    "indeterminate",
                ),
            )
    frame["weighting_status_change"] = frame["u_iid_status"].ne(frame["w_iid_status"])
    frame["design_status_change"] = frame["w_iid_status"].ne(frame["w_design_status"])
    if "assessable" in frame.columns:
        excluded = ~frame["assessable"].astype(bool)
        for col in ("u_iid_status", "w_iid_status", "w_design_status", "paired_status"):
            frame.loc[excluded, col] = pd.NA
        for col in ("paired_evidence", "weighting_status_change", "design_status_change"):
            frame.loc[excluded, col] = False
    return frame


def log_ratio_audit(
    labels: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
    axes: dict[str, np.ndarray],
    group_specs: list[tuple[str, tuple[str, ...]]],
    *,
    family_size: int,
    replicate_weights: np.ndarray | None = None,
    replicate_factor: float = 4.0 / 80.0,
    strata: np.ndarray | None = None,
    psu: np.ndarray | None = None,
    eligible: np.ndarray | None = None,
    ratio_tolerance: float = 1.25,
    min_rows: int = MIN_ROWS,
    min_effective_n: float = MIN_EFFECTIVE_N,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Audit FPR and FNR disparities on the log-ratio scale with tolerance [1/r, r]."""
    y = np.asarray(labels, dtype="int8")
    pred = np.asarray(predictions, dtype="int8")
    w = np.asarray(weights, dtype=float)
    ones = np.ones(len(y), dtype=float)
    critical = float(norm.ppf(1.0 - alpha / (2.0 * family_size)))
    tau = float(np.log(ratio_tolerance))
    rows: list[dict[str, object]] = []

    for endpoint in ("FPR", "FNR"):
        domain, event = endpoint_arrays(y, pred, endpoint, eligible)
        event_f = event.astype(float)
        for group_name, members in group_specs:
            group = np.logical_and.reduce([axes[name] for name in members])
            sides = (domain & group, domain & (~group))
            if any(
                int(side.sum()) < min_rows or effective_n(w[side]) < min_effective_n
                for side in sides
            ):
                continue

            def _log_ratio(weight: np.ndarray) -> np.ndarray | None:
                mat = weight[:, None] if weight.ndim == 1 else weight
                rates = [
                    np.sum(mat[side] * event_f[side, None], axis=0)
                    / np.sum(mat[side], axis=0)
                    for side in sides
                ]
                if any(np.any(~np.isfinite(r)) or np.any(r <= 0.0) for r in rates):
                    return None
                return np.log(rates[0] / rates[1])

            def _log_influence(weight: np.ndarray) -> np.ndarray:
                z = np.zeros(len(y), dtype=float)
                for sign, side in ((1.0, sides[0]), (-1.0, sides[1])):
                    rate = float(np.average(event_f[side], weights=weight[side]))
                    z[side] = (
                        sign
                        * weight[side]
                        * (event_f[side] - rate)
                        / (float(weight[side].sum()) * rate)
                    )
                return z

            u_arr = _log_ratio(ones)
            w_arr = _log_ratio(w)
            if u_arr is None or w_arr is None:
                continue
            u_est = float(u_arr[0])
            w_est = float(w_arr[0])
            iu = _log_influence(ones)
            iw = _log_influence(w)

            if replicate_weights is not None:
                reps = np.asarray(replicate_weights, dtype=float)
                ru = _log_ratio(reps / w[:, None])
                rw = _log_ratio(reps)
                if ru is None or rw is None:
                    continue
                design_var = float(replicate_factor * np.sum((rw - w_est) ** 2))
                paired_var = float(
                    replicate_factor * np.sum(((rw - ru) - (w_est - u_est)) ** 2)
                )
            else:
                assert strata is not None and psu is not None
                design_var = float(taylor_covariance(iw[:, None], strata, psu)[0, 0])
                paired_var = float(
                    taylor_covariance((iw - iu)[:, None], strata, psu)[0, 0]
                )

            u_se = float(np.sqrt(max(float(iu @ iu), 0.0)))
            w_iid_se = float(np.sqrt(max(float(iw @ iw), 0.0)))
            w_design_se = float(np.sqrt(max(design_var, 0.0)))
            paired_se = float(np.sqrt(max(paired_var, 0.0)))
            paired_shift = w_est - u_est

            u_lo, u_hi, u_status = status_from_se(u_est, u_se, critical, tolerance=tau)
            wi_lo, wi_hi, wi_status = status_from_se(
                w_est, w_iid_se, critical, tolerance=tau
            )
            wd_lo, wd_hi, wd_status = status_from_se(
                w_est, w_design_se, critical, tolerance=tau
            )
            p_lo, p_hi, p_status = contrast_from_se(paired_shift, paired_se, critical)

            rows.append(
                {
                    "endpoint": endpoint,
                    "group": group_name,
                    "depth": len(members),
                    "family_size": family_size,
                    "assessable": True,
                    "u_iid_ratio": float(np.exp(u_est)),
                    "w_iid_ratio": float(np.exp(w_est)),
                    "u_iid_log_se": u_se,
                    "w_iid_log_se": w_iid_se,
                    "w_design_log_se": w_design_se,
                    "u_iid_status": u_status,
                    "w_iid_status": wi_status,
                    "w_design_status": wd_status,
                    "paired_log_shift": paired_shift,
                    "paired_log_se": paired_se,
                    "paired_lower": p_lo,
                    "paired_upper": p_hi,
                    "paired_status": p_status,
                    "paired_evidence": p_status != "indeterminate",
                    "weighting_status_change": u_status != wi_status,
                    "design_status_change": wi_status != wd_status,
                }
            )
    return pd.DataFrame(rows)
