"""Arm R does not beat the aligned embedding on a known confounder."""

from care_trace.arms import fit_arm
from care_trace.designs import confounding_clinical, paired_mae_contrast


REPRESENTATION = {
    "device": "cpu",
    "pca_variance": 0.9,
    "hidden": 32,
    "latent": "same_as_clinical",
    "epochs": 80,
    "batch_size": 128,
    "learning_rate": 0.01,
    "weight_decay": 0.0,
}


def test_permuted_embedding_does_not_beat_the_aligned_embedding():
    rows = []
    for seed in range(6):
        draw = confounding_clinical(n=400, seed=seed, tau=1.0)
        for arm in ("D", "R"):
            fit, _loss = fit_arm(
                draw.demographic,
                draw.extra,
                draw.treatment,
                draw.outcome,
                arm,
                n_splits=4,
                seed=seed,
                clip=0.001,
                representation=REPRESENTATION,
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
    contrast = paired_mae_contrast(rows, "D", "R")
    assert contrast["challenger_wins_beyond_mc_error"] is False
