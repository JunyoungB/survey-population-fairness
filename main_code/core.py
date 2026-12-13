"""Core estimation, covariance, simultaneous interval, and status routines."""

from __future__ import annotations

import itertools
from statistics import NormalDist

import numpy as np
import pandas as pd


ALPHA = 0.05
TOLERANCE = 0.05
MIN_ROWS = 100
MIN_EFFECTIVE_N = 50.0
ENDPOINTS = ("ERR", "FPR", "FNR")


def conjunctions(axis_names: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
    """Return all nonempty conjunctions of the provided binary indicator names."""
    return [
        (" and ".join(members), members)
        for depth in range(1, len(axis_names) + 1)
        for members in itertools.combinations(axis_names, depth)
    ]


def endpoint_arrays(
    labels: np.ndarray,
    predictions: np.ndarray,
    endpoint: str,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean evaluation domain and error-event masks for ERR, FPR, or FNR."""
    mask = (
        np.ones(len(labels), dtype=bool)
        if eligible is None
        else np.asarray(eligible, dtype=bool)
    )
    if endpoint == "ERR":
        return mask, predictions != labels
    if endpoint == "FPR":
        return mask & (labels == 0), predictions == 1
    if endpoint == "FNR":
        return mask & (labels == 1), predictions == 0
    raise ValueError(f"Unsupported endpoint: {endpoint}")


def effective_n(weights: np.ndarray) -> float:
    """Compute the effective sample size (sum w)^2 / sum(w^2), returning 0 when empty."""
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0
    total = float(w.sum())
    sq_total = float(np.square(w).sum())
    if total <= 0.0 or sq_total <= 0.0:
        return 0.0
    return total * total / sq_total


def disparity_matrix(
    weights: np.ndarray,
    groups: np.ndarray,
    domain: np.ndarray,
    event: np.ndarray,
) -> np.ndarray:
    """Compute Hajek group-minus-complement disparities for one or more weight columns."""
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        w = w[:, None]
    group_domain = groups * domain[:, None]
    complement_domain = (1.0 - groups) * domain[:, None]
    group_rate = (w.T @ (group_domain * event[:, None])) / (w.T @ group_domain)
    complement_rate = (
        w.T @ (complement_domain * event[:, None])
    ) / (w.T @ complement_domain)
    return group_rate - complement_rate


def influence_matrix(
    weights: np.ndarray,
    groups: np.ndarray,
    domain: np.ndarray,
    event: np.ndarray,
) -> np.ndarray:
    """Linearized Hajek influence contributions for group-minus-complement disparities."""
    w = np.asarray(weights, dtype=float)
    group_domain = groups * domain[:, None]
    complement_domain = (1.0 - groups) * domain[:, None]
    group_denominator = w @ group_domain
    complement_denominator = w @ complement_domain
    group_rate = (w @ (group_domain * event[:, None])) / group_denominator
    complement_rate = (
        w @ (complement_domain * event[:, None])
    ) / complement_denominator
    return (
        w[:, None]
        * group_domain
        / group_denominator[None, :]
        * (event[:, None] - group_rate[None, :])
        - w[:, None]
        * complement_domain
        / complement_denominator[None, :]
        * (event[:, None] - complement_rate[None, :])
    )


def iid_covariance(influence: np.ndarray) -> np.ndarray:
    """Row-IID sandwich covariance estimate."""
    return influence.T @ influence


def replicate_covariance(
    estimate: np.ndarray,
    replicate_estimates: np.ndarray,
    factor: float = 4.0 / 80.0,
) -> np.ndarray:
    """Replicate-weight covariance (SDR factor 4/80 for ACS; jackknife 59/60 for RECS)."""
    centered = replicate_estimates - estimate[None, :]
    return factor * (centered.T @ centered)


def taylor_covariance(
    influence: np.ndarray,
    strata: np.ndarray,
    psu: np.ndarray,
) -> np.ndarray:
    """Stratified clustered Taylor-linearization covariance with centered singletons."""
    keys = pd.DataFrame({"stratum": strata, "psu": psu})
    totals = pd.DataFrame(influence).groupby([keys.stratum, keys.psu]).sum()
    strata_values = totals.index.get_level_values(0).to_numpy()
    z = totals.to_numpy()
    grand_mean = z.mean(axis=0)
    covariance = np.zeros((influence.shape[1], influence.shape[1]), dtype=float)
    for stratum in np.unique(strata_values):
        block = z[strata_values == stratum]
        if len(block) == 1:
            centered = block - grand_mean
            covariance += centered.T @ centered
        else:
            centered = block - block.mean(axis=0, keepdims=True)
            covariance += len(block) / (len(block) - 1.0) * (centered.T @ centered)
    return covariance


def classify_interval(
    lower: float,
    upper: float,
    tolerance: float = TOLERANCE,
) -> str:
    """Classify an interval into within_tolerance, beyond_tolerance, or indeterminate."""
    if lower >= -tolerance and upper <= tolerance:
        return "within_tolerance"
    if upper < -tolerance or lower > tolerance:
        return "beyond_tolerance"
    return "indeterminate"


def status_from_se(
    estimate: float,
    standard_error: float,
    critical: float,
    tolerance: float = TOLERANCE,
) -> tuple[float, float, str]:
    """Construct simultaneous confidence bounds and classify audit status."""
    lower = estimate - critical * standard_error
    upper = estimate + critical * standard_error
    return lower, upper, classify_interval(lower, upper, tolerance=tolerance)


def contrast_from_se(
    estimate: float,
    standard_error: float,
    critical: float,
) -> tuple[float, float, str]:
    """Construct simultaneous confidence bounds for the paired weighting contrast."""
    lower = estimate - critical * standard_error
    upper = estimate + critical * standard_error
    if lower > 0.0:
        label = "positive"
    elif upper < 0.0:
        label = "negative"
    else:
        label = "indeterminate"
    return lower, upper, label


def audit_family(
    labels: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
    axes: dict[str, np.ndarray],
    group_specs: list[tuple[str, tuple[str, ...]]],
    *,
    replicate_weights: np.ndarray | None = None,
    replicate_factor: float = 4.0 / 80.0,
    strata: np.ndarray | None = None,
    psu: np.ndarray | None = None,
    eligible: np.ndarray | None = None,
    min_rows: int = MIN_ROWS,
    min_effective_n: float = MIN_EFFECTIVE_N,
    alpha: float = ALPHA,
    tolerance: float = TOLERANCE,
) -> pd.DataFrame:
    """Compute U-IID, W-IID, W-Design, and paired weighting intervals for a family."""
    family_size = len(group_specs) * len(ENDPOINTS)
    critical = NormalDist().inv_cdf(1.0 - alpha / (2.0 * family_size))
    all_groups = np.column_stack(
        [
            np.logical_and.reduce([axes[name] for name in members])
            for _, members in group_specs
        ]
    )
    ones = np.ones(len(labels), dtype=float)
    relative_replicates = (
        replicate_weights / weights[:, None] if replicate_weights is not None else None
    )

    rows: list[dict[str, object]] = []
    positions: list[int] = []
    u_estimate_blocks: list[np.ndarray] = []
    w_estimate_blocks: list[np.ndarray] = []
    u_influence_blocks: list[np.ndarray] = []
    w_influence_blocks: list[np.ndarray] = []
    w_replicate_blocks: list[np.ndarray] = []
    u_replicate_blocks: list[np.ndarray] = []

    for endpoint in ENDPOINTS:
        domain, event = endpoint_arrays(labels, predictions, endpoint, eligible)
        active_groups: list[int] = []
        active_positions: list[int] = []

        for group_index, (group_name, members) in enumerate(group_specs):
            group = all_groups[:, group_index]
            group_domain = group & domain
            complement_domain = (~group) & domain
            raw_group = int(group_domain.sum())
            raw_complement = int(complement_domain.sum())
            eff_group = effective_n(weights[group_domain])
            eff_complement = effective_n(weights[complement_domain])
            assessable = (
                raw_group >= min_rows
                and raw_complement >= min_rows
                and eff_group >= min_effective_n
                and eff_complement >= min_effective_n
            )
            if assessable and replicate_weights is not None:
                assessable = bool(
                    np.all(replicate_weights[group_domain].sum(axis=0) > 0.0)
                    and np.all(replicate_weights[complement_domain].sum(axis=0) > 0.0)
                )
            rows.append(
                {
                    "endpoint": endpoint,
                    "group": group_name,
                    "depth": len(members),
                    "family_size": family_size,
                    "assessable": assessable,
                    "raw_group": raw_group if assessable else pd.NA,
                    "raw_complement": raw_complement if assessable else pd.NA,
                    "effective_n_group": eff_group if assessable else np.nan,
                    "effective_n_complement": eff_complement if assessable else np.nan,
                }
            )
            if assessable:
                active_groups.append(group_index)
                active_positions.append(len(rows) - 1)

        if not active_groups:
            continue

        groups = all_groups[:, active_groups].astype(float)
        u_estimate_blocks.append(disparity_matrix(ones, groups, domain, event)[0])
        w_estimate_blocks.append(disparity_matrix(weights, groups, domain, event)[0])
        u_influence_blocks.append(influence_matrix(ones, groups, domain, event))
        w_influence_blocks.append(influence_matrix(weights, groups, domain, event))
        positions.extend(active_positions)
        if replicate_weights is not None:
            w_replicate_blocks.append(
                disparity_matrix(replicate_weights, groups, domain, event)
            )
            u_replicate_blocks.append(
                disparity_matrix(relative_replicates, groups, domain, event)
            )

    if not positions:
        return pd.DataFrame(rows)

    u_estimates = np.concatenate(u_estimate_blocks)
    w_estimates = np.concatenate(w_estimate_blocks)
    u_influence = np.column_stack(u_influence_blocks)
    w_influence = np.column_stack(w_influence_blocks)
    u_covariance = iid_covariance(u_influence)
    w_iid_covariance = iid_covariance(w_influence)
    difference = w_estimates - u_estimates

    if replicate_weights is not None:
        w_replicates = np.column_stack(w_replicate_blocks)
        u_replicates = np.column_stack(u_replicate_blocks)
        design_covariance = replicate_covariance(
            w_estimates, w_replicates, factor=replicate_factor
        )
        paired_covariance = replicate_covariance(
            difference, w_replicates - u_replicates, factor=replicate_factor
        )
    else:
        assert strata is not None and psu is not None
        design_covariance = taylor_covariance(w_influence, strata, psu)
        paired_covariance = taylor_covariance(w_influence - u_influence, strata, psu)

    for local_index, row_index in enumerate(positions):
        row = rows[row_index]
        estimates = {
            "u_iid": u_estimates[local_index],
            "w_iid": w_estimates[local_index],
            "w_design": w_estimates[local_index],
        }
        covariances = {
            "u_iid": u_covariance,
            "w_iid": w_iid_covariance,
            "w_design": design_covariance,
        }
        for name, estimate in estimates.items():
            se = float(np.sqrt(max(covariances[name][local_index, local_index], 0.0)))
            lower, upper, label = status_from_se(
                float(estimate), se, critical, tolerance=tolerance
            )
            row[f"{name}_estimate"] = float(estimate)
            row[f"{name}_se"] = se
            row[f"{name}_lower"] = lower
            row[f"{name}_upper"] = upper
            row[f"{name}_status"] = label

        paired_estimate = float(difference[local_index])
        paired_se = float(np.sqrt(max(paired_covariance[local_index, local_index], 0.0)))
        paired_lower, paired_upper, paired_label = contrast_from_se(
            paired_estimate, paired_se, critical
        )
        row["paired_estimate"] = paired_estimate
        row["paired_se"] = paired_se
        row["paired_lower"] = paired_lower
        row["paired_upper"] = paired_upper
        row["paired_status"] = paired_label
        row["paired_evidence"] = paired_label != "indeterminate"
        row["weighting_status_change"] = row["u_iid_status"] != row["w_iid_status"]
        row["design_status_change"] = row["w_iid_status"] != row["w_design_status"]
        row["design_se_ratio"] = (
            row["w_design_se"] / row["w_iid_se"] if row["w_iid_se"] > 0 else np.nan
        )

    return pd.DataFrame(rows)
