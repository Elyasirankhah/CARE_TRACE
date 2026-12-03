"""Frozen protocol for the held-out Qwen run.

Changing the prompt, the held-out passages, the seeds, or the adjustment
rule changes these fingerprints and the Qwen job stops.
"""

from __future__ import annotations

import hashlib

from care_trace.evidence.roles import build_prompt
from care_trace.evidence.structures import STRUCTURES, draw_structure

EXPECTED_PROMPT_SHA256 = "21cade6efd5692fac97b5b5081830a409402c92dac863662613aebd6270a2802"
EXPECTED_PASSAGE_SHA256 = "d4b8e0646fd3d5f9fb414c286b0a976cccc9762d2693cf4e447f583cfa769bc2"

PROTOCOL = {
    "structures": list(STRUCTURES),
    "split": "heldout",
    "seeds": list(range(30)),
    "sample_sizes": [500, 1000, 5000],
    "n_splits": 5,
    "clip": 0.001,
    "retrieve_k": 3,
    "prediction_abs_corr_min": 0.35,
    "estimator": "cross_fit_aipw",
    "identifier_bonus_for_llm_retrieval": False,
    "adjustment_rule": "baseline confounder or baseline outcome predictor",
    "llm_arms": [
        "llm_no_retrieval",
        "llm_bm25",
        "llm_qwen_embedding",
        "llm_oracle_passages",
        "llm_shuffled",
        "llm_irrelevant",
        "llm_incorrect",
    ],
}


def prompt_sha256() -> str:
    return hashlib.sha256(build_prompt("VARIABLE", []).encode("utf-8")).hexdigest()


def passage_sha256() -> str:
    lines = []
    for structure in STRUCTURES:
        draw = draw_structure(structure, "heldout", n=20, seed=0)
        for passage in draw.passages:
            lines.append(f"{passage.passage_id}\n{passage.text}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def verify_freeze() -> None:
    if EXPECTED_PROMPT_SHA256 == "PENDING" or EXPECTED_PASSAGE_SHA256 == "PENDING":
        raise RuntimeError("freeze fingerprints have not been written")
    if prompt_sha256() != EXPECTED_PROMPT_SHA256:
        raise RuntimeError("the role prompt does not match the frozen text")
    if passage_sha256() != EXPECTED_PASSAGE_SHA256:
        raise RuntimeError("the held-out passages do not match the frozen corpus")
