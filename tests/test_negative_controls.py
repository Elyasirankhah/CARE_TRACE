"""Random-embedding controls must keep the permuted columns in the matrix."""

import numpy as np

from care_trace.negative_controls import design_matrix, permute_columns


def _blocks():
    demographics = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    clinical = np.array([[1.0], [0.0], [1.0], [0.0]])
    embeddings = np.array(
        [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ]
    )
    return demographics, clinical, embeddings


def test_permutation_preserves_values_and_changes_order():
    _, _, embeddings = _blocks()
    permuted = permute_columns(embeddings, seed=0)
    assert permuted.shape == embeddings.shape
    for column in range(embeddings.shape[1]):
        assert sorted(permuted[:, column].tolist()) == sorted(embeddings[:, column].tolist())
    assert not np.array_equal(permuted, embeddings)


def test_random_embedding_arm_is_wider_than_demographics():
    demographics, clinical, embeddings = _blocks()
    demographics_only = design_matrix(
        demographics, clinical, embeddings, mode="demographics"
    )
    randomized = design_matrix(
        demographics, clinical, embeddings, mode="random_embeddings", seed=0
    )
    learned = design_matrix(
        demographics, clinical, embeddings, mode="embeddings", seed=0
    )
    assert demographics_only.shape[1] == demographics.shape[1]
    expected_width = demographics.shape[1] + clinical.shape[1] + embeddings.shape[1]
    assert randomized.shape == (len(demographics), expected_width)
    assert learned.shape == randomized.shape
    # The embedding block differs, so the negative control is not a copy of
    # the learned-embedding arm and is not a copy of demographics-only.
    assert not np.array_equal(randomized, learned)
    assert randomized.shape[1] > demographics_only.shape[1]


def test_legacy_prefix_filter_would_have_dropped_permuted_columns():
    """The original pipeline asked for columns whose names start with emb_.

    After renaming permuted columns to rand_emb_*, that filter matched
    nothing and the negative-control arm collapsed to structured covariates.
    This test locks the failure mode so the new matrix builder cannot repeat it.
    """
    feature_names = ["age", "sex", "rand_emb_0", "rand_emb_1"]
    legacy_kept = [name for name in feature_names if name.startswith("emb_")]
    assert legacy_kept == []
    randomized = design_matrix(*_blocks(), mode="random_embeddings", seed=1)
    assert randomized.shape[1] == 5
