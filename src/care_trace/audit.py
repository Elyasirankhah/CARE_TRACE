"""Audit a covariate decision. An include list is not a validated adjustment set.

The helpers below call the same labeling rule and the same retrieval
scores as the study. They do not read a participant table, and they do
not send text to an external model.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from care_trace.clinical.prepare import clinical_label
from care_trace.evidence.corpus import Passage
from care_trace.evidence.retrieve import Bm25Retriever, Hit


def label_decision(record: dict, shown_ids: Iterable[str], arm: str = "bm25") -> str:
    """Return include, exclude, or unresolved for one model record.

    On a retrieval arm, an empty citation or a citation outside the shown
    set is unresolved. Timing other than baseline is exclude. Adjust plus
    a confounder or outcome-predictor role is include. Every other complete
    record is exclude.
    """
    return clinical_label(record, set(shown_ids), arm=arm)


def covariate_report(labels: dict[str, str], timing: dict[str, str]) -> dict:
    """Split labels into the baseline decision set.

    A covariate enters that set only when ``timing`` says baseline.
    ``validated_causal_estimate`` is always false.
    """
    selected: list[str] = []
    excluded: list[str] = []
    unresolved: list[str] = []
    clock: list[str] = []
    for name, label in labels.items():
        if timing.get(name) != "baseline":
            clock.append(name)
            continue
        if label == "include":
            selected.append(name)
        elif label == "unresolved":
            unresolved.append(name)
        else:
            excluded.append(name)
    return {
        "selected": selected,
        "excluded": excluded,
        "unresolved": unresolved,
        "excluded_by_chart_clock": clock,
        "incomplete": bool(unresolved),
        "validated_causal_estimate": False,
    }


def bm25_hits(passages: list[Passage], query: str, k: int = 3, bonus: bool = False) -> list[Hit]:
    """Top-k BM25 hits. The study retrieval calls this with the identifier bonus off."""
    return Bm25Retriever(passages, k1=1.5, b=0.75).query(query, k, bonus=bonus)


def embedding_hits(
    query: np.ndarray,
    vectors: np.ndarray,
    ids: list[str],
    k: int = 3,
) -> list[tuple[str, float]]:
    """Top-k dot products of L2-normalized vectors. No identifier bonus and no FAISS index."""
    if len(ids) != len(vectors):
        raise ValueError("one vector is required per passage id")
    if k < 1:
        raise ValueError("k must be at least 1")
    query = np.asarray(query, dtype=float).reshape(-1)
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise ValueError("query and passage vectors must share a dimension")
    query = query / max(float(np.linalg.norm(query)), 1e-12)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    scores = matrix @ query
    order = np.argsort(-scores)[: min(k, len(ids))]
    return [(ids[int(index)], float(scores[int(index)])) for index in order]
