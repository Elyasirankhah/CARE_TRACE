"""IHDP NPCI files as shipped by the CEVAE repository.

Column order follows ``datasets.py`` in that repository: treatment,
factual outcome, counterfactual outcome, mu0, mu1, then 25 covariates.
Covariate names and order follow ``covariateNames`` in
``vdorie/npci`` ``examples/ihdp_sim/data.R``. Potential outcomes are not
sign-flipped.

The factual outcome is the only outcome the estimator sees. ``mu0`` and
``mu1`` are ground truth.
"""

from __future__ import annotations

from urllib.request import urlopen

import numpy as np

# Order is the NPCI select-covariate vector, not a relabeling of the CSV.
COVARIATE_NAMES: tuple[str, ...] = (
    "bw",
    "b.head",
    "preterm",
    "birth.o",
    "nnhealth",
    "momage",
    "sex",
    "twin",
    "b.marr",
    "mom.lths",
    "mom.hs",
    "mom.scoll",
    "cig",
    "first",
    "booze",
    "drugs",
    "work.dur",
    "prenatal",
    "ark",
    "ein",
    "har",
    "mia",
    "pen",
    "tex",
    "was",
)

# Family structure, maternal age and education, marital and work status, study site.
DEMOGRAPHIC_NAMES: tuple[str, ...] = (
    "birth.o",
    "momage",
    "sex",
    "twin",
    "b.marr",
    "mom.lths",
    "mom.hs",
    "mom.scoll",
    "first",
    "work.dur",
    "ark",
    "ein",
    "har",
    "mia",
    "pen",
    "tex",
    "was",
)

# Infant measurements and maternal pregnancy exposures or prenatal care.
# These descriptions are the published NPCI names, not labels inferred from the outcome.
CLINICAL_NAMES: tuple[str, ...] = (
    "bw",
    "b.head",
    "preterm",
    "nnhealth",
    "cig",
    "booze",
    "drugs",
    "prenatal",
)

# CEVAE notes that covariate index 13 ("first") is coded {1, 2} in these files.
FIRST_BORN_INDEX = COVARIATE_NAMES.index("first")


def assert_column_partition() -> None:
    if set(DEMOGRAPHIC_NAMES) & set(CLINICAL_NAMES):
        raise ValueError("demographic and clinical names overlap")
    if set(DEMOGRAPHIC_NAMES) | set(CLINICAL_NAMES) != set(COVARIATE_NAMES):
        raise ValueError("demographic and clinical names do not cover the NPCI list")


def column_index(names: tuple[str, ...]) -> list[int]:
    assert_column_partition()
    return [COVARIATE_NAMES.index(name) for name in names]


def download_replication(url: str, destination) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())


def load_replication(path) -> dict:
    """Load one headerless NPCI file and refuse it if the known column check fails."""
    matrix = np.loadtxt(path, delimiter=",")
    if matrix.ndim != 2 or matrix.shape[1] != 30:
        raise ValueError(f"{path} does not have 30 columns")
    treatment = matrix[:, 0]
    if not set(np.unique(treatment)).issubset({0.0, 1.0}):
        raise ValueError(f"{path} treatment column is not binary")
    covariates = matrix[:, 5:]
    first_born = set(np.unique(covariates[:, FIRST_BORN_INDEX]))
    if not first_born.issubset({1.0, 2.0}):
        raise ValueError(
            "covariate index 13 is not coded {1, 2}; the NPCI name order was not confirmed"
        )
    mu0 = matrix[:, 3]
    mu1 = matrix[:, 4]
    return {
        "treatment": treatment.astype(int),
        "outcome": matrix[:, 1].astype(float),
        "mu0": mu0.astype(float),
        "mu1": mu1.astype(float),
        "covariates": covariates.astype(float),
        "ate": float(np.mean(mu1 - mu0)),
    }
