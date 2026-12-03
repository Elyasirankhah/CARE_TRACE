"""Freeze the adjustment set, then score it with the existing AIPW estimator.

Cross-fit folds, the clip, and the estimand stay fixed across arms.
Incremental policy effects are not compared here.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from care_trace.aipw import cross_fit_aipw
from care_trace.evidence.corpus import Passage, synthetic_passage
from care_trace.evidence.graphs import (
    GraphDraw,
    baseline_names,
    demographic_names,
    oracle_names,
)
from care_trace.evidence.retrieve import Bm25Retriever, query_text
from care_trace.evidence.roles import DevelopmentReader, RoleDecision
from care_trace.propensity import cross_fit_propensity, safe_auc


def matrix_for(draw: GraphDraw, names: list[str]) -> np.ndarray:
    ordered = list(dict.fromkeys(names))
    if not ordered:
        ordered = demographic_names(draw)
    return np.column_stack([draw.columns[name] for name in ordered])


def prediction_names(draw: GraphDraw, threshold: float) -> list[str]:
    """In-sample correlation screen. The threshold is config, not an ATE search."""
    treatment = draw.treatment.astype(float)
    chosen = []
    for name, column in draw.columns.items():
        with_treatment = _abs_corr(column, treatment)
        with_outcome = _abs_corr(column, draw.outcome)
        if max(with_treatment, with_outcome) >= threshold:
            chosen.append(name)
    return chosen


def _abs_corr(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) < 1e-8 or np.std(right) < 1e-8:
        return 0.0
    return float(abs(np.corrcoef(left, right)[0, 1]))


def accepts_adjustment(decision: RoleDecision) -> bool:
    """Baseline confounders and baseline outcome predictors may be adjusted.

    Instruments, mediators, colliders, irrelevant variables, and
    post-treatment measures stay out. The phrase reader still marks baseline
    outcome predictors as do_not_adjust, so this does not change that arm.
    """
    return (
        decision.citation_ok
        and decision.adjustment == "adjust"
        and decision.role in {"confounder", "outcome_predictor"}
        and decision.timing == "baseline"
    )


def accepted_names(decisions: list[RoleDecision]) -> list[str]:
    return [decision.variable for decision in decisions if accepts_adjustment(decision)]


def classify_variables(draw: GraphDraw, passages: list[Passage], reader, k: int) -> list[RoleDecision]:
    retriever = Bm25Retriever(passages)
    by_id = {passage.passage_id: passage for passage in passages}
    decisions = []
    for name in draw.columns:
        hits = retriever.query(query_text(name), k)
        decisions.append(reader.decide(name, hits, by_id))
    return decisions


def shuffled_passages(draw: GraphDraw, seed: int) -> list[Passage]:
    """Keep each passage id and variable token, but move the cue to another variable."""
    relevant = [passage for passage in draw.passages if passage.passage_id.endswith(":relevant")]
    cues = [passage.text.split(". ", 1)[1] for passage in relevant]
    order = np.random.default_rng(seed).permutation(len(cues))
    moved = {
        passage.variable: cues[int(index)]
        for passage, index in zip(relevant, order)
    }
    rebuilt = []
    for passage in draw.passages:
        if passage.variable in moved and passage.passage_id.endswith(":relevant"):
            rebuilt.append(
                replace(
                    passage,
                    text=f"Variable {passage.variable}. {moved[passage.variable]}",
                )
            )
        else:
            rebuilt.append(passage)
    return rebuilt


def incorrect_passages(draw: GraphDraw) -> list[Passage]:
    """Swap confounder cues with collider cues, and instrument cues with mediator cues."""
    confounders = [name for name, spec in draw.truth.items() if spec.role == "confounder"]
    colliders = [name for name, spec in draw.truth.items() if spec.role == "collider"]
    instruments = [name for name, spec in draw.truth.items() if spec.role == "instrument"]
    mediators = [name for name, spec in draw.truth.items() if spec.role == "mediator"]
    donor = {**_pair(confounders, colliders), **_pair(instruments, mediators)}
    relevant = {
        passage.variable: passage.text.split(". ", 1)[1]
        for passage in draw.passages
        if passage.passage_id.endswith(":relevant")
    }
    rebuilt = []
    for passage in draw.passages:
        if passage.variable in donor and passage.passage_id.endswith(":relevant"):
            cue = relevant[donor[passage.variable]]
            rebuilt.append(replace(passage, text=f"Variable {passage.variable}. {cue}"))
        else:
            rebuilt.append(passage)
    return rebuilt


def irrelevant_passages(draw: GraphDraw) -> list[Passage]:
    rebuilt = []
    for passage in draw.passages:
        if passage.passage_id.endswith(":relevant"):
            rebuilt.append(
                synthetic_passage(
                    passage.passage_id,
                    passage.variable,
                    (
                        f"Variable {passage.variable}. A note about cargo insurance "
                        "and harbor depth. It does not discuss rehabilitation or readmission."
                    ),
                    draw.name,
                )
            )
        else:
            rebuilt.append(passage)
    return rebuilt


def _pair(left: list[str], right: list[str]) -> dict[str, str]:
    if not left or not right:
        return {}
    mapping = {}
    for index, name in enumerate(left):
        mapping[name] = right[index % len(right)]
    for index, name in enumerate(right):
        mapping[name] = left[index % len(left)]
    return mapping


def arm_columns(draw: GraphDraw, reader, k: int, prediction_threshold: float) -> dict[str, list[str]]:
    correct = classify_variables(draw, draw.passages, reader, k)
    shuffled = classify_variables(draw, shuffled_passages(draw, seed=19), reader, k)
    incorrect = classify_variables(draw, incorrect_passages(draw), reader, k)
    irrelevant = classify_variables(draw, irrelevant_passages(draw), reader, k)
    no_evidence = [
        reader.decide(name, [], {passage.passage_id: passage for passage in draw.passages})
        for name in draw.columns
    ]
    return {
        "demographics": demographic_names(draw),
        "full_clinical": baseline_names(draw),
        "prediction": prediction_names(draw, prediction_threshold),
        "llm_no_evidence": demographic_names(draw) + accepted_names(no_evidence),
        "care_trace": demographic_names(draw) + accepted_names(correct),
        "care_trace_shuffled": demographic_names(draw) + accepted_names(shuffled),
        "care_trace_irrelevant": demographic_names(draw) + accepted_names(irrelevant),
        "care_trace_incorrect": demographic_names(draw) + accepted_names(incorrect),
        "oracle": oracle_names(draw),
        "_decisions": {
            "care_trace": correct,
            "care_trace_shuffled": shuffled,
            "care_trace_irrelevant": irrelevant,
            "care_trace_incorrect": incorrect,
            "llm_no_evidence": no_evidence,
        },
    }


def fit_arm(
    draw: GraphDraw,
    names: list[str],
    n_splits: int,
    seed: int,
    clip: float,
) -> dict:
    features = matrix_for(draw, names)
    fit = cross_fit_aipw(
        features,
        draw.treatment,
        draw.outcome,
        n_splits=n_splits,
        seed=seed,
        clip=clip,
    )
    propensity = cross_fit_propensity(
        features,
        draw.treatment,
        n_splits=n_splits,
        seed=seed,
    )
    weights = draw.treatment / propensity + (1.0 - draw.treatment) / (1.0 - propensity)
    # Kish ESS. Weights near 1, which happen when the propensity matches
    # treatment almost perfectly, give an ESS ratio near 1 even if a
    # covariate standardized difference is large.
    ess = float(weights.sum() ** 2 / np.sum(weights**2))
    return {
        "estimate": fit.estimate,
        "ci_low": fit.ci_low,
        "ci_high": fit.ci_high,
        "truth": draw.ate,
        "abs_error": abs(fit.estimate - draw.ate),
        "bias_draw": fit.estimate - draw.ate,
        "ess": ess,
        "ess_ratio": ess / len(draw.treatment),
        "weight_p50": float(np.quantile(weights, 0.50)),
        "weight_p99": float(np.quantile(weights, 0.99)),
        "weight_max": float(np.max(weights)),
        "propensity_auroc": safe_auc(draw.treatment, propensity),
        "max_abs_smd": max_abs_smd(features, draw.treatment),
        "n_columns": int(features.shape[1]),
        "columns": list(dict.fromkeys(names)) or demographic_names(draw),
    }


def max_abs_smd(features: np.ndarray, treatment: np.ndarray) -> float:
    treated = treatment.astype(bool)
    values = []
    for column in features.T:
        left = column[treated]
        right = column[~treated]
        scale = np.sqrt((left.var(ddof=1) + right.var(ddof=1)) / 2.0)
        gap = abs(float(left.mean() - right.mean()))
        if scale < 1e-8:
            values.append(1e6 if gap > 1e-8 else 0.0)
        else:
            values.append(gap / scale)
    return float(max(values, default=0.0))
