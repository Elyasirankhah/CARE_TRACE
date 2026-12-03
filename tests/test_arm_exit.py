"""Exit check for arms A and B on generators with a known effect."""

from care_trace.designs import (
    arm_contrast,
    confounding_clinical,
    noise_extra,
    repeat_arms,
)


def _run(generator):
    seeds = list(range(12))
    return repeat_arms(generator, seeds=seeds, n=700, n_splits=5, clip=0.001, tau=1.0)


def test_clinical_confounder_lowers_absolute_error():
    contrast = arm_contrast(_run(confounding_clinical))
    assert contrast["mae_b"] < contrast["mae_a"]
    assert contrast["b_wins_beyond_mc_error"]


def test_noise_columns_do_not_win_beyond_monte_carlo_error():
    contrast = arm_contrast(_run(noise_extra))
    assert not contrast["b_wins_beyond_mc_error"]
