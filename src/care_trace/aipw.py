"""Cross-fit augmented inverse probability weighting.

The primary interval is the normal approximation to the cross-fit
influence function. It is not a bootstrap of frozen scores. Propensity
clipping keeps every unit in the sample; it does not change the
population the way trimming would.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


PRIMARY_INTERVAL = "cross_fit_influence_function"
FROZEN_SCORE_BOOTSTRAP = "frozen_score_bootstrap"


@dataclass(frozen=True)
class IntervalResult:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    procedure: str
    scores: np.ndarray


def _logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)


def nuisance_predictions(
    x_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold propensity and outcome predictions for one test fold."""
    t_train = np.asarray(t_train).astype(int)
    y_train = np.asarray(y_train, dtype=float)
    if len(np.unique(t_train)) < 2:
        raise ValueError("a training fold has only one treatment class")
    treated = t_train == 1
    if treated.sum() < 2 or (~treated).sum() < 2:
        raise ValueError("a training fold has fewer than two units in a class")

    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(x_train)
    scaled_test = scaler.transform(x_test)
    propensity_model = _logistic()
    propensity_model.fit(scaled_train, t_train)
    propensity = propensity_model.predict_proba(scaled_test)[:, 1]

    outcome_treated = LinearRegression().fit(x_train[treated], y_train[treated])
    outcome_control = LinearRegression().fit(x_train[~treated], y_train[~treated])
    return (
        propensity,
        outcome_control.predict(x_test),
        outcome_treated.predict(x_test),
    )


def influence_scores(
    t: np.ndarray,
    y: np.ndarray,
    propensity: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
) -> np.ndarray:
    """AIPW scores. Their mean is the ATE estimate."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    propensity = np.asarray(propensity, dtype=float)
    mu0 = np.asarray(mu0, dtype=float)
    mu1 = np.asarray(mu1, dtype=float)
    return (
        (mu1 - mu0)
        + t * (y - mu1) / propensity
        - (1.0 - t) * (y - mu0) / (1.0 - propensity)
    )


def interval_from_scores(
    scores: np.ndarray,
    procedure: str,
    quantile: float = 0.975,
) -> IntervalResult:
    scores = np.asarray(scores, dtype=float)
    estimate = float(scores.mean())
    se = float(scores.std(ddof=1) / np.sqrt(len(scores)))
    z = float(norm.ppf(quantile))
    return IntervalResult(
        estimate=estimate,
        se=se,
        ci_low=estimate - z * se,
        ci_high=estimate + z * se,
        procedure=procedure,
        scores=scores,
    )


def cross_fit_aipw(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
    clip: float = 1e-3,
    quantile: float = 0.975,
) -> IntervalResult:
    """Fit propensity and outcome models out of fold, then form the AIPW interval.

    ``seed`` fixes the stratified fold assignment. The interval uses the
    influence scores from those folds. It does not resample them.
    """
    X = np.asarray(X, dtype=float)
    t = np.asarray(t).astype(int)
    y = np.asarray(y, dtype=float)
    if not (len(X) == len(t) == len(y)):
        raise ValueError("X, t, and y must have the same number of rows")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(np.unique(t)) < 2:
        raise ValueError("treatment must contain both 0 and 1")
    if not 0 < clip < 0.5:
        raise ValueError("clip must lie in (0, 0.5)")

    counts = np.bincount(t)
    if counts.min() < n_splits:
        raise ValueError("each treatment class needs at least n_splits rows")

    propensity = np.empty(len(t), dtype=float)
    mu0 = np.empty(len(t), dtype=float)
    mu1 = np.empty(len(t), dtype=float)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(X, t):
        propensity[test_idx], mu0[test_idx], mu1[test_idx] = nuisance_predictions(
            X[train_idx],
            t[train_idx],
            y[train_idx],
            X[test_idx],
        )

    propensity = np.clip(propensity, clip, 1.0 - clip)
    scores = influence_scores(t, y, propensity, mu0, mu1)
    return interval_from_scores(scores, PRIMARY_INTERVAL, quantile=quantile)


def frozen_score_bootstrap(
    scores: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> IntervalResult:
    """Percentile interval from resampling scores that were already computed.

    This does not refit the propensity or outcome models. It is not the
    primary interval.
    """
    scores = np.asarray(scores, dtype=float)
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2")
    rng = np.random.default_rng(seed)
    n = len(scores)
    draws = np.empty(n_boot, dtype=float)
    for draw in range(n_boot):
        draws[draw] = scores[rng.integers(0, n, size=n)].mean()
    estimate = float(scores.mean())
    se = float(scores.std(ddof=1) / np.sqrt(n))
    low, high = np.quantile(draws, [0.025, 0.975])
    return IntervalResult(
        estimate=estimate,
        se=se,
        ci_low=float(low),
        ci_high=float(high),
        procedure=FROZEN_SCORE_BOOTSTRAP,
        scores=scores,
    )
