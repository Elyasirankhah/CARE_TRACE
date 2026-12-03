"""Cross-fitted propensity scores are not the in-sample fitted values."""

import numpy as np

from care_trace.propensity import (
    cross_fit_propensity,
    in_sample_propensity,
    safe_auc,
)


def _noise_design(n: int = 80, p: int = 40, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    t = rng.integers(0, 2, size=n)
    return X, t


def test_cross_fit_covers_every_row_and_is_reproducible():
    X, t = _noise_design()
    first = cross_fit_propensity(X, t, n_splits=4, seed=1)
    second = cross_fit_propensity(X, t, n_splits=4, seed=1)
    assert first.shape == (len(t),)
    assert np.isfinite(first).all()
    assert ((first > 0) & (first < 1)).all()
    np.testing.assert_allclose(first, second)


def test_in_sample_auc_exceeds_cross_fit_auc_under_pure_noise():
    # With more noise columns than the sample can support, an in-sample
    # logistic fit separates the training labels. Held-out scores should
    # not keep that separation.
    X, t = _noise_design()
    in_sample = in_sample_propensity(X, t)
    held_out = cross_fit_propensity(X, t, n_splits=4, seed=1)
    assert safe_auc(t, in_sample) > safe_auc(t, held_out) + 0.15
    assert not np.allclose(in_sample, held_out)


def test_cross_fit_rejects_a_single_class():
    X = np.ones((10, 2))
    t = np.zeros(10, dtype=int)
    try:
        cross_fit_propensity(X, t, n_splits=2, seed=0)
    except ValueError as exc:
        assert "both 0 and 1" in str(exc)
    else:
        raise AssertionError("single-class treatment was accepted")
