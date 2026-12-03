"""Checks that do not load Qwen weights."""

import json
from pathlib import Path

import numpy as np

from care_trace.evidence.decision_cache import cache_key, load_decisions, store_decisions
from care_trace.evidence.roles import RoleDecision, parse_model_json
from care_trace.evidence.selection import accepts_adjustment as selection_accepts
from care_trace.evidence.selection import fit_arm, max_abs_smd
from care_trace.evidence.structures import draw_structure


def test_adjustment_keeps_a_baseline_outcome_predictor():
    predictor = RoleDecision(
        "v", "outcome_predictor", "baseline", ("p1",), "before treatment", "adjust", True, "qwen3-8b"
    )
    confounder = RoleDecision(
        "c", "confounder", "baseline", ("p1",), "common cause", "adjust", True, "qwen3-8b"
    )
    instrument = RoleDecision(
        "z", "instrument", "baseline", ("p1",), "only treatment", "adjust", True, "qwen3-8b"
    )
    late = RoleDecision(
        "m", "outcome_predictor", "post_treatment", ("p1",), "after", "adjust", True, "qwen3-8b"
    )
    assert selection_accepts(predictor) and selection_accepts(confounder)
    assert not selection_accepts(instrument)
    assert not selection_accepts(late)


def test_json_parser_abstains_on_bad_citations_and_is_repeatable():
    text = json.dumps(
        {
            "role": "confounder",
            "timing": "baseline",
            "passage_ids": ["missing"],
            "reasoning": "cited a passage that was not retrieved",
            "adjustment": "adjust",
        }
    )
    first = parse_model_json(text, "v", set())
    second = parse_model_json(text, "v", set())
    assert first == second
    assert first.role == "confounder"
    assert first.timing == "baseline"
    assert first.passage_ids == ("missing",)
    assert first.model_adjustment == "adjust"
    assert first.citation_ok is False
    assert first.rejection == "incorrect citation identifiers"
    assert not selection_accepts(first)
    kept = parse_model_json(
        json.dumps(
            {
                "role": "outcome_predictor",
                "timing": "baseline",
                "passage_ids": ["p1"],
                "reasoning": "known before treatment and predicts the outcome only",
                "adjustment": "adjust",
            }
        ),
        "v",
        {"p1"},
    )
    assert kept.role == "outcome_predictor"
    assert kept.adjustment == "adjust"
    assert kept.citation_ok is True
    forced = parse_model_json(
        json.dumps(
            {
                "role": "instrument",
                "timing": "baseline",
                "passage_ids": ["p1"],
                "reasoning": "the model asked to adjust an instrument",
                "adjustment": "adjust",
            }
        ),
        "v",
        {"p1"},
    )
    assert forced.adjustment == "do_not_adjust"
    unknown = parse_model_json(
        json.dumps(
            {
                "role": "unknown",
                "timing": "unknown",
                "passage_ids": ["p1"],
                "reasoning": "the passages do not state a role",
                "adjustment": "adjust",
            }
        ),
        "v",
        {"p1"},
    )
    assert unknown.adjustment == "abstain"
    assert unknown.rejection == "unknown evidence must abstain"
    no_passages = parse_model_json(
        json.dumps(
            {
                "role": "confounder",
                "timing": "baseline",
                "passage_ids": [],
                "reasoning": "no passage was shown",
                "adjustment": "adjust",
            }
        ),
        "v",
        set(),
    )
    assert no_passages.citation_ok is True
    assert no_passages.adjustment == "adjust"
    assert selection_accepts(no_passages)
    truncated = parse_model_json('{"role": "confounder", "timing": "baseline"', "v", {"p1"})
    assert truncated.rejection == "output truncation"
    assert truncated.reasoning == "the model did not return JSON"
    assert truncated.raw_text.startswith("{")
    late_clock = parse_model_json(
        json.dumps(
            {
                "role": "outcome_predictor",
                "timing": "post_treatment",
                "passage_ids": ["p1"],
                "reasoning": "the model called the timing post treatment",
                "adjustment": "adjust",
            }
        ),
        "v",
        {"p1"},
    )
    assert late_clock.model_adjustment == "adjust"
    assert late_clock.adjustment == "do_not_adjust"
    assert late_clock.rejection == "adjustment rule"
    assert late_clock.timing == "post_treatment"


def test_decision_cache_roundtrip(tmp_path: Path):
    decision = RoleDecision(
        "v", "confounder", "baseline", ("p1",), "reason", "adjust", True, "qwen3-8b"
    )
    path = tmp_path / "cache.json"
    store_decisions(path, [decision])
    loaded = load_decisions(path)
    assert loaded == [decision]
    assert cache_key("mixed", "heldout", "llm_bm25", "same") == cache_key(
        "mixed", "heldout", "llm_bm25", "same"
    )


def test_matched_extreme_propensities_keep_ess_high_while_smd_is_large():
    treatment = np.array([0] * 200 + [1] * 200)
    propensity = np.where(treatment == 1, 0.999, 0.001)
    weights = treatment / propensity + (1 - treatment) / (1 - propensity)
    ess_ratio = (weights.sum() ** 2 / np.sum(weights**2)) / len(treatment)
    proxy = treatment.astype(float) * 5
    smd = max_abs_smd(proxy.reshape(-1, 1), treatment)
    assert ess_ratio > 0.99
    assert smd > 5
    assert weights.max() < 1.01


def test_pretreatment_set_drops_post_treatment_columns():
    draw = draw_structure("leakage", "heldout", n=30, seed=0)
    pretreatment = [name for name, factor in draw.factors.items() if factor.timing == "baseline"]
    assert not any(name.endswith("_proxy") for name in pretreatment)
    assert any(name.endswith("_proxy") for name in draw.groups["full"])
    assert any(name.endswith("_confounder") for name in pretreatment)
    fitted = fit_arm(
        draw_structure("leakage", "heldout", n=500, seed=0),
        draw_structure("leakage", "heldout", n=500, seed=0).groups["full"],
        n_splits=5,
        seed=0,
        clip=0.001,
    )
    assert fitted["ess_ratio"] > 0.95
    assert fitted["propensity_auroc"] > 0.99
    assert fitted["max_abs_smd"] > 5
    assert fitted["weight_p99"] < 5
