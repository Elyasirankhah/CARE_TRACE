"""Cross-fit AIPW for arms A–D and the permuted-embedding arm R.

Arms C, D, and R build their clinical features inside each training fold.
Arm R keeps the permuted embedding columns.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from care_trace.aipw import (
    PRIMARY_INTERVAL,
    cross_fit_aipw,
    influence_scores,
    interval_from_scores,
    nuisance_predictions,
)
from care_trace.representations import fold_matrices

ARMS = ("A", "B", "C", "D", "R")


def fit_arm(
    demographic: np.ndarray,
    clinical: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    arm: str,
    n_splits: int,
    seed: int,
    clip: float,
    representation: dict,
):
    """Estimate the ATE for one arm. Returns the interval and the mean encoder loss."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    demographic = np.asarray(demographic, dtype=float)
    clinical = np.asarray(clinical, dtype=float)
    treatment = np.asarray(treatment).astype(int)
    outcome = np.asarray(outcome, dtype=float)
    if arm in {"A", "B"}:
        features = demographic if arm == "A" else np.hstack([demographic, clinical])
        return cross_fit_aipw(
            features,
            treatment,
            outcome,
            n_splits=n_splits,
            seed=seed,
            clip=clip,
        ), None

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if treatment.min() < 0 or len(np.unique(treatment)) < 2:
        raise ValueError("treatment must contain both 0 and 1")
    if np.bincount(treatment).min() < n_splits:
        raise ValueError("each treatment class needs at least n_splits rows")

    propensity = np.empty(len(treatment), dtype=float)
    mu0 = np.empty(len(treatment), dtype=float)
    mu1 = np.empty(len(treatment), dtype=float)
    losses: list[float] = []
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(demographic, treatment)):
        x_train, x_test, loss = fold_matrices(
            demographic,
            clinical,
            train_idx,
            test_idx,
            arm,
            seed=seed * 100 + fold_id,
            representation=representation,
        )
        if loss is not None:
            losses.append(loss)
        propensity[test_idx], mu0[test_idx], mu1[test_idx] = nuisance_predictions(
            x_train,
            treatment[train_idx],
            outcome[train_idx],
            x_test,
        )
    propensity = np.clip(propensity, clip, 1.0 - clip)
    scores = influence_scores(treatment, outcome, propensity, mu0, mu1)
    result = interval_from_scores(scores, PRIMARY_INTERVAL)
    mean_loss = float(np.mean(losses)) if losses else None
    return result, mean_loss
