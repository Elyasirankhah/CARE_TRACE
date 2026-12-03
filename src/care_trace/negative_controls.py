"""Negative controls for representation and adjustment experiments.

Randomized embeddings are column-wise permutations of the real embedding
matrix. They stay in the design matrix. Dropping them would make the
negative-control arm identical to the structured arm.
"""

from __future__ import annotations

import numpy as np


def permute_columns(values: np.ndarray, seed: int) -> np.ndarray:
    """Independently permute each column. Row count and values are preserved."""
    matrix = np.asarray(values, dtype=float).copy()
    if matrix.ndim != 2:
        raise ValueError("values must be a 2-d array")
    rng = np.random.default_rng(seed)
    for column in range(matrix.shape[1]):
        matrix[:, column] = rng.permutation(matrix[:, column])
    return matrix


def design_matrix(
    demographics: np.ndarray,
    clinical: np.ndarray | None,
    embeddings: np.ndarray | None,
    mode: str,
    seed: int = 0,
) -> np.ndarray:
    """Build one ablation matrix.

    Modes
    -----
    demographics
        Demographic columns only.
    conventional
        Demographics plus conventional clinical columns.
    embeddings
        Demographics, conventional clinical columns, and learned embeddings.
        Embeddings must be built from the same clinical information as
        ``clinical`` when that comparison is the scientific claim.
    random_embeddings
        Same columns as ``embeddings``, with embedding columns permuted.
    """
    demographics = np.asarray(demographics, dtype=float)
    blocks: list[np.ndarray] = [demographics]

    if mode == "demographics":
        return np.hstack(blocks)

    if clinical is None and mode in {"conventional", "embeddings", "random_embeddings"}:
        raise ValueError(f"mode {mode} requires a clinical block")

    if mode == "conventional":
        blocks.append(np.asarray(clinical, dtype=float))
        return np.hstack(blocks)

    if embeddings is None:
        raise ValueError(f"mode {mode} requires an embedding block")
    embedding_block = np.asarray(embeddings, dtype=float)

    if mode == "random_embeddings":
        embedding_block = permute_columns(embedding_block, seed)
    elif mode != "embeddings":
        raise ValueError(f"unknown mode: {mode}")

    if clinical is not None:
        blocks.append(np.asarray(clinical, dtype=float))
    blocks.append(embedding_block)
    return np.hstack(blocks)
