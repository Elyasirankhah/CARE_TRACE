"""IHDP arm columns come from the NPCI name list, and the outcome sign is kept."""

import numpy as np

from care_trace.ihdp import (
    CLINICAL_NAMES,
    COVARIATE_NAMES,
    DEMOGRAPHIC_NAMES,
    FIRST_BORN_INDEX,
    assert_column_partition,
    load_replication,
)


def _write_matrix(path, first_born_value: float):
    rng = np.random.default_rng(0)
    covariates = rng.normal(size=(20, 25))
    covariates[:, FIRST_BORN_INDEX] = first_born_value
    covariates[0, FIRST_BORN_INDEX] = 1.0
    treatment = np.array([0, 1] * 10, dtype=float)
    outcome = rng.normal(size=20)
    counterfactual = rng.normal(size=20)
    mu0 = np.full(20, 1.0)
    mu1 = np.full(20, 4.0)
    matrix = np.column_stack(
        [treatment, outcome, counterfactual, mu0, mu1, covariates]
    )
    np.savetxt(path, matrix, delimiter=",")


def test_demographic_and_clinical_names_partition_the_dictionary():
    assert_column_partition()
    assert len(COVARIATE_NAMES) == 25
    assert "bw" in CLINICAL_NAMES
    assert "momage" in DEMOGRAPHIC_NAMES
    assert FIRST_BORN_INDEX == 13


def test_ground_truth_keeps_the_file_sign(tmp_path):
    path = tmp_path / "ihdp.csv"
    _write_matrix(path, first_born_value=2.0)
    loaded = load_replication(path)
    assert loaded["ate"] == 3.0
    assert loaded["outcome"].shape == (20,)


def test_name_order_check_rejects_an_unexpected_code(tmp_path):
    path = tmp_path / "ihdp.csv"
    _write_matrix(path, first_born_value=0.0)
    try:
        load_replication(path)
    except ValueError as exc:
        assert "name order" in str(exc)
    else:
        raise AssertionError("unexpected first-born coding was accepted")
