"""Treatment coding is defined by the time window, not by which arm is larger."""

import numpy as np

from care_trace.treatment import early_treatment_indicator


def test_window_inclusive_and_missing_is_unexposed():
    days = np.array([0, 3, 4, -1, np.nan, 1.5])
    coded = early_treatment_indicator(days, window=(0, 3))
    assert coded.tolist() == [1, 1, 0, 0, 0, 1]


def test_majority_arm_is_not_flipped():
    # Most patients fall inside the window. Coding must stay T=1 for them.
    days = np.array([0, 1, 1, 2, 2, 9])
    coded = early_treatment_indicator(days, window=(0, 3))
    assert int(coded.sum()) == 5
    assert coded.tolist() == [1, 1, 1, 1, 1, 0]


def test_swapping_labels_reverses_the_risk_difference():
    days = np.array([0, 1, 8, 9])
    outcome = np.array([1.0, 1.0, 0.0, 0.0])
    treated = early_treatment_indicator(days, window=(0, 3)).astype(bool)
    risk_difference = outcome[treated].mean() - outcome[~treated].mean()
    flipped = ~treated
    flipped_difference = outcome[flipped].mean() - outcome[~flipped].mean()
    assert risk_difference == 1.0
    assert flipped_difference == -1.0
