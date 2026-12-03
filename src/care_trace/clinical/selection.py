"""Baseline LASSO for the clinical notebook.

The penalties are the ones already frozen for the synthetic selector.
This module does not draw a graph and does not open a participant file.
Lagged in-hospital columns are rejected if they are offered as candidates.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.preprocessing import StandardScaler

from care_trace.evidence.heldout_estimation import LASSO_ALPHA, LASSO_C


def select_names(x: np.ndarray, target: np.ndarray, names: list[str], mode: str) -> list[str]:
    if any(str(name).startswith("tv_") for name in names):
        raise ValueError("Lagged in-hospital columns are not baseline LASSO candidates")
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError("The candidate matrix and the name list do not match")
    if matrix.shape[1] == 0:
        return []
    keep = np.std(matrix, axis=0) >= 1e-8
    if not np.any(keep):
        return []
    if not np.all(keep):
        narrowed = [name for name, flag in zip(names, keep) if flag]
        return select_names(matrix[:, keep], target, narrowed, mode)
    scaled = StandardScaler().fit_transform(matrix)
    if mode == "treatment":
        if len(np.unique(target)) < 2:
            return []
        model = LogisticRegression(solver="liblinear", C=LASSO_C, l1_ratio=1.0, max_iter=200)
        model.fit(scaled, np.asarray(target).astype(int))
        coef = np.asarray(model.coef_).ravel()
    elif mode == "outcome":
        model = Lasso(alpha=LASSO_ALPHA, max_iter=2000)
        model.fit(scaled, np.asarray(target, dtype=float))
        coef = np.asarray(model.coef_).ravel()
    else:
        raise ValueError("mode must be treatment or outcome")
    return [name for name, weight in zip(names, coef) if abs(float(weight)) > 1e-6]
