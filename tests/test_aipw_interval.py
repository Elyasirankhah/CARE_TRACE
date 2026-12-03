"""The primary ATE interval is the cross-fit influence function."""

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression

from care_trace.aipw import (
    FROZEN_SCORE_BOOTSTRAP,
    PRIMARY_INTERVAL,
    cross_fit_aipw,
    frozen_score_bootstrap,
)
from care_trace.designs import confounding_clinical


def test_primary_interval_matches_the_influence_function():
    draw = confounding_clinical(n=400, seed=3)
    features = np.hstack([draw.demographic, draw.extra])
    result = cross_fit_aipw(features, draw.treatment, draw.outcome, n_splits=4, seed=0)
    assert result.procedure == PRIMARY_INTERVAL
    se = result.scores.std(ddof=1) / np.sqrt(len(result.scores))
    z = norm.ppf(0.975)
    np.testing.assert_allclose(result.ci_low, result.estimate - z * se)
    np.testing.assert_allclose(result.ci_high, result.estimate + z * se)
    np.testing.assert_allclose(result.estimate, result.scores.mean())


def test_primary_interval_is_not_the_frozen_score_bootstrap():
    draw = confounding_clinical(n=400, seed=3)
    features = np.hstack([draw.demographic, draw.extra])
    result = cross_fit_aipw(features, draw.treatment, draw.outcome, n_splits=4, seed=0)
    frozen = frozen_score_bootstrap(result.scores, n_boot=300, seed=1)
    assert frozen.procedure == FROZEN_SCORE_BOOTSTRAP
    assert result.procedure != frozen.procedure
    assert not np.allclose(
        [result.ci_low, result.ci_high],
        [frozen.ci_low, frozen.ci_high],
    )


def test_frozen_score_bootstrap_does_not_refit(monkeypatch):
    def fail_fit(self, *args, **kwargs):
        raise AssertionError("nuisance model was refit")

    monkeypatch.setattr(LogisticRegression, "fit", fail_fit)
    monkeypatch.setattr(LinearRegression, "fit", fail_fit)
    scores = np.array([0.2, 1.0, -0.4, 0.5, 0.1, 2.0, -1.0, 0.3])
    frozen = frozen_score_bootstrap(scores, n_boot=40, seed=0)
    assert frozen.procedure == FROZEN_SCORE_BOOTSTRAP
    assert frozen.estimate == float(scores.mean())
