"""Cross-fit AIPW and IPW on one simulated graph.

Feature selection for the data-driven arms sees the training fold only.
The same fold seed is used for every arm on a draw. The IPW interval is the
Horvitz-Thompson variance of the cross-fit scores. It treats the propensity
as fixed, so it is not the AIPW influence-function interval.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from care_trace.aipw import influence_scores, interval_from_scores, nuisance_predictions
from care_trace.evidence.revised_simulation import RevisedDraw, names_for
from care_trace.evidence.selection import max_abs_smd
from care_trace.propensity import safe_auc

PREDICTION_THRESHOLD = 0.35
# C=0.2 on standardized covariates. C=1 left a nonzero weight on pure noise.
LASSO_C = 0.2
LASSO_ALPHA = 0.02
FIXED_ARMS = ("demographics", "full_pretreatment", "oracle_minimal", "oracle_efficient")
DATA_ARMS = ("prediction", "prediction_pretreatment", "lasso", "double_lasso")


def ipw_scores(t: np.ndarray, y: np.ndarray, propensity: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    propensity = np.asarray(propensity, dtype=float)
    return t * y / propensity - (1.0 - t) * y / (1.0 - propensity)


def candidate_names(draw: RevisedDraw) -> list[str]:
    return list(draw.factors)


def fit_draw(draw: RevisedDraw, n_splits: int, seed: int, clip: float, extra_arms: dict[str, list[str]] | None = None) -> list[dict]:
    rows = []
    for arm in FIXED_ARMS:
        rows.extend(_fit_arm(draw, arm, names_for(draw, arm), n_splits, seed, clip, select=None))
    for arm in DATA_ARMS:
        rows.extend(_fit_arm(draw, arm, candidate_names(draw), n_splits, seed, clip, select=arm))
    for arm, names in (extra_arms or {}).items():
        rows.extend(_fit_arm(draw, arm, names, n_splits, seed, clip, select=None))
    return rows


def _fit_arm(draw, arm, pool, n_splits, seed, clip, select) -> list[dict]:
    try:
        return _score_rows(draw, arm, pool, n_splits, seed, clip, select)
    except ValueError as exc:
        return [_failed(draw, arm, estimator, str(exc)) for estimator in ("aipw", "ipw")]


def _failed(draw, arm, estimator, message: str) -> dict:
    return {
        "graph": draw.graph,
        "n": draw.n,
        "seed": draw.seed,
        "arm": arm,
        "estimator": estimator,
        "status": "fit_failed",
        "failure": message,
        "truth": draw.ate,
    }


def _score_rows(draw, arm, pool, n_splits, seed, clip, select) -> list[dict]:
    t = np.asarray(draw.treatment).astype(int)
    y = np.asarray(draw.outcome, dtype=float)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    propensity = np.empty(len(t), dtype=float)
    mu0 = np.empty(len(t), dtype=float)
    mu1 = np.empty(len(t), dtype=float)
    chosen_folds = []
    matrix = np.column_stack([draw.columns[name] for name in pool])
    for train_idx, test_idx in splitter.split(matrix, t):
        chosen = _choose(draw, pool, matrix[train_idx], t[train_idx], y[train_idx], select)
        if not chosen:
            chosen = names_for(draw, "demographics")
        chosen_folds.append(chosen)
        train_x = np.column_stack([draw.columns[name][train_idx] for name in chosen])
        test_x = np.column_stack([draw.columns[name][test_idx] for name in chosen])
        propensity[test_idx], mu0[test_idx], mu1[test_idx] = nuisance_predictions(
            train_x, t[train_idx], y[train_idx], test_x
        )
    raw = propensity.copy()
    propensity = np.clip(propensity, clip, 1.0 - clip)
    selected = _majority(chosen_folds, n_splits)
    features = np.column_stack([draw.columns[name] for name in selected]) if selected else np.column_stack(
        [draw.columns[name] for name in names_for(draw, "demographics")]
    )
    weights = np.where(t == 1, 1.0 / propensity, 1.0 / (1.0 - propensity))
    quality = _set_quality(selected, draw)
    shared = {
        "graph": draw.graph,
        "n": int(draw.n),
        "seed": int(draw.seed),
        "arm": arm,
        "status": "ok",
        "truth": draw.ate,
        "ess_treated": _ess(weights[t == 1]),
        "ess_control": _ess(weights[t == 0]),
        "propensity_auroc": safe_auc(t, propensity),
        "propensity_min": float(raw.min()),
        "propensity_max": float(raw.max()),
        "positivity_violation_rate": float(np.mean((raw < clip) | (raw > 1.0 - clip))),
        "max_abs_smd": max_abs_smd(features, t),
        "weighted_max_abs_smd": _weighted_max_abs_smd(features, t, weights),
        "n_columns": len(selected),
        "selected": selected,
        **quality,
    }
    rows = []
    packed = {
        "aipw": influence_scores(t, y, propensity, mu0, mu1),
        "ipw": ipw_scores(t, y, propensity),
    }
    labels = {"aipw": "cross_fit_influence_function", "ipw": "ipw_horvitz_thompson"}
    for estimator, scores in packed.items():
        interval = interval_from_scores(scores, labels[estimator])
        rows.append(
            {
                **shared,
                "estimator": estimator,
                "estimate": interval.estimate,
                "ci_low": interval.ci_low,
                "ci_high": interval.ci_high,
                "abs_error": abs(interval.estimate - draw.ate),
                "bias_draw": interval.estimate - draw.ate,
                "width": interval.ci_high - interval.ci_low,
                "covered": bool(interval.ci_low <= draw.ate <= interval.ci_high),
            }
        )
    return rows


def _choose(draw, pool, x_train, t_train, y_train, select):
    if select is None:
        return list(pool)
    if select in {"prediction", "prediction_pretreatment"}:
        return _prediction(draw, pool, x_train, t_train, y_train, select == "prediction_pretreatment")
    treatment_names = _sparse(x_train, t_train, pool, "treatment")
    if select == "lasso":
        return treatment_names
    outcome_names = _sparse(x_train, y_train, pool, "outcome")
    return list(dict.fromkeys(treatment_names + outcome_names))


def _prediction(draw, pool, x_train, t_train, y_train, pretreatment_only) -> list[str]:
    chosen = []
    for index, name in enumerate(pool):
        factor = draw.factors[name]
        if pretreatment_only and factor.timing != "baseline":
            continue
        if max(_corr(x_train[:, index], t_train), _corr(x_train[:, index], y_train)) >= PREDICTION_THRESHOLD:
            chosen.append(name)
    return chosen


def _sparse(x_train, target, pool, mode: str) -> list[str]:
    if np.std(x_train, axis=0).min() < 1e-8 and x_train.shape[1] > 1:
        keep = np.std(x_train, axis=0) >= 1e-8
        if not np.any(keep):
            return []
        narrowed = [name for name, flag in zip(pool, keep) if flag]
        found = _sparse(x_train[:, keep], target, narrowed, mode)
        return found
    scaled = StandardScaler().fit_transform(x_train)
    if mode == "treatment":
        if len(np.unique(target)) < 2:
            return []
        model = LogisticRegression(solver="liblinear", C=LASSO_C, l1_ratio=1.0, max_iter=200)
        model.fit(scaled, np.asarray(target).astype(int))
        coef = np.asarray(model.coef_).ravel()
    else:
        model = Lasso(alpha=LASSO_ALPHA, max_iter=2000)
        model.fit(scaled, np.asarray(target, dtype=float))
        coef = np.asarray(model.coef_).ravel()
    return [name for name, weight in zip(pool, coef) if abs(float(weight)) > 1e-6]


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) < 1e-8 or np.std(right) < 1e-8:
        return 0.0
    return float(abs(np.corrcoef(left, right)[0, 1]))


def _majority(folds: list[list[str]], n_splits: int) -> list[str]:
    counts: dict[str, int] = {}
    for names in folds:
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    threshold = n_splits / 2.0
    return [name for name, count in counts.items() if count > threshold]


def _ess(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    if len(weights) == 0 or np.sum(weights**2) == 0:
        return 0.0
    return float(np.sum(weights) ** 2 / np.sum(weights**2))


def _weighted_max_abs_smd(features: np.ndarray, treatment: np.ndarray, weights: np.ndarray) -> float:
    treated = treatment.astype(bool)
    values = []
    for column in np.asarray(features, dtype=float).T:
        gap = abs(_wmean(column[treated], weights[treated]) - _wmean(column[~treated], weights[~treated]))
        left = column[treated]
        right = column[~treated]
        scale = np.sqrt((left.var(ddof=1) + right.var(ddof=1)) / 2.0)
        if scale < 1e-8:
            values.append(0.0 if gap < 1e-8 else 1e6)
        else:
            values.append(gap / scale)
    return float(max(values, default=0.0))


def _wmean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    if total <= 0:
        return float("nan")
    return float(np.sum(values * weights) / total)


def _set_quality(selected: list[str], draw: RevisedDraw) -> dict:
    chosen = set(selected)
    truth = {
        name
        for name, factor in draw.factors.items()
        if factor.timing == "baseline" and factor.role in {"confounder", "outcome_predictor"}
    }
    confounders = {name for name, factor in draw.factors.items() if factor.role == "confounder" and factor.timing == "baseline"}
    colliders = {name for name, factor in draw.factors.items() if factor.role == "collider"}
    instruments = {name for name, factor in draw.factors.items() if factor.role == "instrument"}
    tp = len(chosen & truth)
    return {
        "adjustment_precision": tp / len(chosen) if chosen else 0.0,
        "adjustment_recall": tp / len(truth) if truth else float("nan"),
        "confounder_recall": len(chosen & confounders) / len(confounders) if confounders else float("nan"),
        "collider_inclusion": len(chosen & colliders) / len(colliders) if colliders else 0.0,
        "instrument_inclusion": len(chosen & instruments) / len(instruments) if instruments else 0.0,
    }
