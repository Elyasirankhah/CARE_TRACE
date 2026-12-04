"""The public audit keeps the study labeling rule and refuses a validated claim."""

import numpy as np

from care_trace.audit import bm25_hits, covariate_report, embedding_hits, label_decision
from care_trace.cli import run_demo
from care_trace.evidence.corpus import synthetic_passage


def _record(**overrides):
    record = {
        "truncated": False,
        "json_valid": True,
        "generated_role": "confounder",
        "final_adjustment": "adjust",
        "generated_citations": ["age:relevant"],
        "known_timing": "baseline",
    }
    record.update(overrides)
    return record


def test_a_citation_outside_the_shown_set_is_unresolved():
    assert label_decision(_record(generated_citations=["other"]), {"age:relevant"}) == "unresolved"


def test_baseline_confounder_with_a_shown_citation_is_include():
    assert label_decision(_record(), {"age:relevant"}) == "include"


def test_post_treatment_timing_is_exclude():
    assert label_decision(_record(known_timing="post_treatment"), {"age:relevant"}) == "exclude"


def test_report_drops_non_baseline_covariates_and_is_not_validated():
    report = covariate_report(
        {"age": "include", "lab": "include", "sex": "unresolved"},
        {"age": "baseline", "lab": "post_treatment", "sex": "baseline"},
    )
    assert report["selected"] == ["age"]
    assert report["excluded_by_chart_clock"] == ["lab"]
    assert report["unresolved"] == ["sex"]
    assert report["incomplete"] is True
    assert report["validated_causal_estimate"] is False


def test_embedding_search_is_a_normalized_dot_product():
    ids = ["near", "far"]
    vectors = np.array([[1.0, 0.0], [0.0, 4.0]])
    hits = embedding_hits(np.array([2.0, 0.0]), vectors, ids, k=1)
    assert hits[0][0] == "near"
    assert hits[0][1] == 1.0


def test_bm25_returns_at_most_three_hits_without_requiring_a_model():
    passages = [
        synthetic_passage(f"p{i}:relevant", "age", f"age before treatment passage {i}", "audit")
        for i in range(5)
    ]
    hits = bm25_hits(passages, "age before treatment", k=3, bonus=False)
    assert len(hits) == 3


def test_demo_states_that_the_include_is_not_validated():
    text = run_demo()
    assert "not a validated adjustment set" in text
    assert "Citation outside the shown set: unresolved" in text
