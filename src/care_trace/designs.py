"""Toy designs with a known average treatment effect.

Arm A uses the demographic block. Arm B appends the second block.
In the confounding design that second block is a real confounder.
In the noise design the confounder is already in the demographic block
and the second block is irrelevant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from care_trace.aipw import cross_fit_aipw


@dataclass(frozen=True)
class ToyDraw:
    demographic: np.ndarray
    extra: np.ndarray
    treatment: np.ndarray
    outcome: np.ndarray
    ate: float


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def confounding_clinical(n: int, seed: int, tau: float = 1.0) -> ToyDraw:
    """Treatment and outcome both depend on the clinical column, not on demographics."""
    rng = np.random.default_rng(seed)
    demographic = rng.normal(size=(n, 2))
    clinical = rng.normal(size=(n, 1))
    propensity = _sigmoid(1.5 * clinical[:, 0])
    treatment = rng.binomial(1, propensity).astype(int)
    outcome = (
        tau * treatment
        + 2.5 * clinical[:, 0]
        + rng.normal(scale=0.5, size=n)
    )
    return ToyDraw(demographic, clinical, treatment, outcome, tau)


def noise_extra(n: int, seed: int, tau: float = 1.0, n_noise: int = 6) -> ToyDraw:
    """The confounder is a demographic column. Extra columns are independent noise."""
    rng = np.random.default_rng(seed)
    demographic = rng.normal(size=(n, 2))
    propensity = _sigmoid(1.0 * demographic[:, 0])
    treatment = rng.binomial(1, propensity).astype(int)
    outcome = (
        tau * treatment
        + 2.0 * demographic[:, 0]
        + rng.normal(scale=0.5, size=n)
    )
    noise = rng.normal(size=(n, n_noise))
    return ToyDraw(demographic, noise, treatment, outcome, tau)


def repeat_arms(
    generator,
    seeds: list[int],
    n: int,
    n_splits: int,
    clip: float,
    tau: float = 1.0,
) -> list[dict]:
    rows: list[dict] = []
    for seed in seeds:
        draw = generator(n=n, seed=seed, tau=tau)
        blocks = {
            "A": draw.demographic,
            "B": np.hstack([draw.demographic, draw.extra]),
        }
        for arm, features in blocks.items():
            fit = cross_fit_aipw(
                features,
                draw.treatment,
                draw.outcome,
                n_splits=n_splits,
                seed=seed,
                clip=clip,
            )
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "estimate": fit.estimate,
                    "ci_low": fit.ci_low,
                    "ci_high": fit.ci_high,
                    "truth": draw.ate,
                }
            )
    return rows


def paired_mae_contrast(rows: list[dict], reference: str, challenger: str) -> dict:
    """Positive gap means the challenger has lower mean absolute error.

    A win requires that gap to exceed its Monte Carlo error.
    """
    by_seed_arm = {(row["seed"], row["arm"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    abs_reference = []
    abs_challenger = []
    for seed in seeds:
        truth = by_seed_arm[(seed, reference)]["truth"]
        abs_reference.append(abs(by_seed_arm[(seed, reference)]["estimate"] - truth))
        abs_challenger.append(abs(by_seed_arm[(seed, challenger)]["estimate"] - truth))
    abs_reference = np.asarray(abs_reference, dtype=float)
    abs_challenger = np.asarray(abs_challenger, dtype=float)
    diff = abs_reference - abs_challenger
    diff_se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    diff_mean = float(diff.mean())

    return {
        "reference": reference,
        "challenger": challenger,
        "mae_reference": float(abs_reference.mean()),
        "mae_challenger": float(abs_challenger.mean()),
        "mae_gap_reference_minus_challenger": diff_mean,
        "mae_gap_se": diff_se,
        "challenger_wins_beyond_mc_error": bool(diff_mean > 1.96 * diff_se),
        "n_seeds": int(len(seeds)),
    }


def arm_contrast(rows: list[dict]) -> dict:
    """Compare mean absolute error. A win requires the gap to exceed Monte Carlo error."""
    paired = paired_mae_contrast(rows, "A", "B")
    return {
        "mae_a": paired["mae_reference"],
        "mae_b": paired["mae_challenger"],
        "mae_gap_a_minus_b": paired["mae_gap_reference_minus_challenger"],
        "mae_gap_se": paired["mae_gap_se"],
        "b_wins_beyond_mc_error": paired["challenger_wins_beyond_mc_error"],
        "n_seeds": paired["n_seeds"],
    }


def summarize_arm(rows: list[dict], arm: str) -> dict:
    selected = [row for row in rows if row["arm"] == arm]
    estimate = np.asarray([row["estimate"] for row in selected], dtype=float)
    truth = np.asarray([row["truth"] for row in selected], dtype=float)
    low = np.asarray([row["ci_low"] for row in selected], dtype=float)
    high = np.asarray([row["ci_high"] for row in selected], dtype=float)
    error = estimate - truth
    covered = (truth >= low) & (truth <= high)
    return {
        "n": int(len(selected)),
        "bias": float(error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "coverage": float(covered.mean()),
        "mean_width": float(np.mean(high - low)),
    }
