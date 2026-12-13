#!/usr/bin/env python3
"""Finite-population validation of the three-view audit.

Each setting generates one fixed finite population and repeatedly samples
primary sampling units within strata to estimate simultaneous coverage for population
disparities and paired weighting contrasts (Supplement Tables 20 and 21).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t as student_t


DEFAULT_OUTPUT = Path("simulation_results")

ALPHA = 0.05
GROUP_COUNT = 7
DEFAULT_REPLICATIONS = 2_000
DEFAULT_SEED = 20_260_725
BASE_PSUS_PER_STRATUM = np.array([40, 48, 56, 64, 72, 80, 88, 96], dtype=int)
PSUS_PER_STRATUM = BASE_PSUS_PER_STRATUM.copy()
PSU_MULTIPLIER = 1
UNITS_PER_PSU = 30


def sample_counts(imbalance: str) -> np.ndarray:
    if imbalance == "balanced":
        counts = PSUS_PER_STRATUM // 4
    elif imbalance == "imbalanced":
        counts = (
            np.array([20, 20, 18, 16, 14, 12, 10, 8], dtype=int)
            * PSU_MULTIPLIER
        )
    else:
        raise ValueError(imbalance)
    if np.any(counts < 2) or np.any(counts >= PSUS_PER_STRATUM):
        raise RuntimeError("invalid stratum sample counts")
    return counts


def conjunction_groups(atoms: np.ndarray) -> np.ndarray:
    columns: list[np.ndarray] = []
    for depth in range(1, 4):
        for members in itertools.combinations(range(3), depth):
            columns.append(np.logical_and.reduce(atoms[:, members], axis=1))
    groups = np.column_stack(columns)
    if groups.shape[1] != GROUP_COUNT:
        raise RuntimeError("seven-group family construction failed")
    return groups


def generate_population(
    rng: np.random.Generator,
    imbalance: str,
    association: str,
    clustering: str,
) -> dict[str, np.ndarray]:
    counts = sample_counts(imbalance)
    inclusion = counts / PSUS_PER_STRATUM
    inverse_inclusion = 1.0 / inclusion
    weight_z = (inverse_inclusion - inverse_inclusion.mean()) / max(
        inverse_inclusion.std(), 1e-12
    )
    association_coefficient = {"none": 0.0, "positive": 0.75}[association]
    cluster_sd = {"low": 0.05, "high": 1.50}[clustering]

    strata: list[np.ndarray] = []
    psus: list[np.ndarray] = []
    atom_rows: list[np.ndarray] = []
    events: list[np.ndarray] = []
    global_psu = 0
    for h, total_psus in enumerate(PSUS_PER_STRATUM):
        p_a = expit(-0.9 + 0.22 * h)
        p_b = expit(0.6 - 0.16 * h)
        p_c = expit(-0.5 + 0.10 * h)
        for _ in range(int(total_psus)):
            atoms = np.column_stack(
                [
                    rng.random(UNITS_PER_PSU) < p_a,
                    rng.random(UNITS_PER_PSU) < p_b,
                    rng.random(UNITS_PER_PSU) < p_c,
                ]
            )
            random_intercept = rng.normal(0.0, 0.40 * cluster_sd)
            random_group_slope = rng.normal(0.0, cluster_sd)
            linear_predictor = (
                -1.85
                + association_coefficient * weight_z[h]
                + 0.70 * atoms[:, 0]
                - 0.40 * atoms[:, 1]
                + 0.50 * atoms[:, 2]
                + random_intercept
                + random_group_slope * atoms[:, 0]
            )
            event = rng.random(UNITS_PER_PSU) < expit(linear_predictor)
            strata.append(np.full(UNITS_PER_PSU, h, dtype=int))
            psus.append(np.full(UNITS_PER_PSU, global_psu, dtype=int))
            atom_rows.append(atoms)
            events.append(event.astype(float))
            global_psu += 1

    stratum = np.concatenate(strata)
    psu = np.concatenate(psus)
    atoms = np.vstack(atom_rows)
    event = np.concatenate(events)
    groups = conjunction_groups(atoms)
    if np.any(groups.sum(axis=0) == 0) or np.any((~groups).sum(axis=0) == 0):
        raise RuntimeError("population contains an empty group or complement")
    pi = inclusion[stratum]
    return {
        "stratum": stratum,
        "psu": psu,
        "event": event,
        "groups": groups,
        "inclusion_probability": pi,
        "sample_counts": counts,
    }


def disparities_and_influence(
    weights: np.ndarray, groups: np.ndarray, event: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    weights = np.asarray(weights, dtype=float)
    group_float = np.asarray(groups, dtype=float)
    complement = 1.0 - group_float
    group_denominator = weights @ group_float
    complement_denominator = weights @ complement
    group_rate = (weights @ (group_float * event[:, None])) / group_denominator
    complement_rate = (
        weights @ (complement * event[:, None])
    ) / complement_denominator
    estimate = group_rate - complement_rate
    influence = (
        weights[:, None]
        * group_float
        / group_denominator[None, :]
        * (event[:, None] - group_rate[None, :])
        - weights[:, None]
        * complement
        / complement_denominator[None, :]
        * (event[:, None] - complement_rate[None, :])
    )
    return estimate, influence


def design_covariance(
    influence: np.ndarray,
    stratum: np.ndarray,
    psu: np.ndarray,
    sample_counts_array: np.ndarray,
) -> np.ndarray:
    covariance = np.zeros((influence.shape[1], influence.shape[1]), dtype=float)
    for h, sampled_count in enumerate(sample_counts_array):
        selected = stratum == h
        sampled_psus = np.unique(psu[selected])
        if len(sampled_psus) != sampled_count:
            raise RuntimeError("sampled PSU count drift")
        totals = np.vstack(
            [influence[psu == cluster].sum(axis=0) for cluster in sampled_psus]
        )
        centered = totals - totals.mean(axis=0, keepdims=True)
        fraction = sampled_count / PSUS_PER_STRATUM[h]
        factor = (1.0 - fraction) * sampled_count / (sampled_count - 1.0)
        covariance += factor * (centered.T @ centered)
    return (covariance + covariance.T) / 2.0


def true_disparity(
    weights: np.ndarray, groups: np.ndarray, event: np.ndarray
) -> np.ndarray:
    return disparities_and_influence(weights, groups, event)[0]


def sample_indices(
    rng: np.random.Generator,
    population: dict[str, np.ndarray],
) -> np.ndarray:
    selected: list[np.ndarray] = []
    stratum = population["stratum"]
    psu = population["psu"]
    for h, count in enumerate(population["sample_counts"]):
        population_psus = np.unique(psu[stratum == h])
        chosen = rng.choice(population_psus, size=int(count), replace=False)
        selected.append(np.flatnonzero(np.isin(psu, chosen)))
    return np.concatenate(selected)


def simulate_setting(
    setting_seed: int,
    replications: int,
    imbalance: str,
    association: str,
    clustering: str,
    critical_reference: str,
) -> dict[str, object]:
    population_rng = np.random.default_rng(setting_seed)
    sample_rng = np.random.default_rng(setting_seed + 1)
    population = generate_population(
        population_rng, imbalance, association, clustering
    )
    groups = population["groups"]
    event = population["event"]
    pi = population["inclusion_probability"]
    population_truth = true_disparity(np.ones(len(event)), groups, event)
    respondent_truth = true_disparity(pi, groups, event)
    shift_truth = population_truth - respondent_truth
    tail_probability = 1.0 - ALPHA / (2.0 * GROUP_COUNT)
    design_degrees_of_freedom = int(
        population["sample_counts"].sum() - len(population["sample_counts"])
    )
    if critical_reference == "normal":
        critical = float(norm.ppf(tail_probability))
    elif critical_reference == "design-t":
        critical = float(student_t.ppf(tail_probability, design_degrees_of_freedom))
    else:
        raise ValueError(critical_reference)
    covered = {"U-IID": 0, "W-IID": 0, "W-Design": 0, "paired": 0}

    for _ in range(replications):
        indexes = sample_indices(sample_rng, population)
        sample_groups = groups[indexes]
        sample_event = event[indexes]
        sample_stratum = population["stratum"][indexes]
        sample_psu = population["psu"][indexes]
        sample_pi = pi[indexes]
        design_weight = 1.0 / sample_pi
        unit_weight = np.ones(len(indexes), dtype=float)

        u_estimate, u_influence = disparities_and_influence(
            unit_weight, sample_groups, sample_event
        )
        w_estimate, w_influence = disparities_and_influence(
            design_weight, sample_groups, sample_event
        )
        u_iid_covariance = u_influence.T @ u_influence
        w_iid_covariance = w_influence.T @ w_influence
        w_design_covariance = design_covariance(
            w_influence,
            sample_stratum,
            sample_psu,
            population["sample_counts"],
        )
        paired_estimate = w_estimate - u_estimate
        paired_covariance = design_covariance(
            w_influence - u_influence,
            sample_stratum,
            sample_psu,
            population["sample_counts"],
        )
        # All seven simultaneous intervals must cover the corresponding targets.
        for name, estimate, target, covariance in (
            ("U-IID", u_estimate, population_truth, u_iid_covariance),
            ("W-IID", w_estimate, population_truth, w_iid_covariance),
            ("W-Design", w_estimate, population_truth, w_design_covariance),
            ("paired", paired_estimate, shift_truth, paired_covariance),
        ):
            half_width = critical * np.sqrt(np.maximum(np.diag(covariance), 0.0))
            covered[name] += int(np.all(np.abs(estimate - target) <= half_width))

    return {
        "sampling": imbalance,
        "clustering": clustering,
        "reference": critical_reference,
        "sampled_psus": int(population["sample_counts"].sum()),
        **{key: count / replications for key, count in covered.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replications", type=int, default=DEFAULT_REPLICATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--critical-reference",
        choices=("normal", "design-t"),
        default="normal",
    )
    parser.add_argument("--psu-multiplier", type=int, default=1)
    parser.add_argument(
        "--scope",
        choices=("all", "challenging"),
        default="all",
        help="challenging runs only imbalanced, positive-association settings",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    global PSUS_PER_STRATUM, PSU_MULTIPLIER
    args = parse_args()
    if args.replications < 100:
        raise ValueError("at least 100 replications are required")
    if args.psu_multiplier < 1:
        raise ValueError("PSU multiplier must be positive")
    PSU_MULTIPLIER = int(args.psu_multiplier)
    PSUS_PER_STRATUM = BASE_PSUS_PER_STRATUM * PSU_MULTIPLIER
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # The setting indices identify the independent random streams in the study.
    settings = [
        (1, "balanced", "none", "low"),
        (2, "balanced", "none", "high"),
        (7, "imbalanced", "positive", "low"),
        (8, "imbalanced", "positive", "high"),
    ]
    rows = [
        simulate_setting(
            args.seed + index * 100_000,
            args.replications,
            imbalance,
            association,
            clustering,
            args.critical_reference,
        )
        for index, imbalance, association, clustering in settings
        if args.scope == "all" or imbalance == "imbalanced"
    ]
    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "coverage.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
