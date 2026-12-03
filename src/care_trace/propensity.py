"""Propensity scores with out-of-fold predictions.

In-sample scores are available only for comparison. Primary scores are
cross-fitted so that a unit's score is not produced by a model trained on
that unit.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold


def _logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=500, solver="lbfgs", C=1.0)


def in_sample_propensity(X: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Fit and score on the same rows. For diagnostics, not primary use."""
    t = np.asarray(t).astype(int)
    model = _logistic()
    probabilities = model.fit(X, t).predict_proba(X)[:, 1]
    return np.clip(probabilities, 1e-4, 1 - 1e-4)


def cross_fit_propensity(
    X: np.ndarray,
    t: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold P(T=1 | X).

    ``n_splits`` must leave at least one treated and one control unit in
    every training fold. The caller chooses a split count that the sample
    can support.
    """
    X = np.asarray(X, dtype=float)
    t = np.asarray(t).astype(int)
    if len(X) != len(t):
        raise ValueError("X and t must have the same number of rows")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(np.unique(t)) < 2:
        raise ValueError("treatment must contain both 0 and 1")

    scores = np.empty(len(t), dtype=float)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(X):
        if len(np.unique(t[train_idx])) < 2:
            raise ValueError("a training fold has only one treatment class")
        model = _logistic()
        model.fit(X[train_idx], t[train_idx])
        scores[test_idx] = model.predict_proba(X[test_idx])[:, 1]
    return np.clip(scores, 1e-4, 1 - 1e-4)


def safe_auc(t: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC, or NaN when a score vector has a single class."""
    t = np.asarray(t).astype(int)
    if len(np.unique(t)) < 2:
        return float("nan")
    return float(roc_auc_score(t, scores))
