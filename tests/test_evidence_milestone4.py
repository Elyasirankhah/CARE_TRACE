"""Milestone 4 fixtures. These tests do not load Qwen weights."""

import torch

from care_trace.evidence.corpus import publication_passage, synthetic_passage
from care_trace.evidence.graphs import draw_graph
from care_trace.evidence.retrieve import (
    Bm25Retriever,
    FaissRetriever,
    TfidfRetriever,
    hashing_embed,
    mean_reciprocal_rank,
    query_text,
    recall_at_k,
    relevant_ids,
)
from care_trace.evidence.roles import (
    DevelopmentReader,
    assert_qwen8b_device,
    build_prompt,
    validate_payload,
)
from care_trace.evidence.selection import (
    accepted_names,
    classify_variables,
    incorrect_passages,
    prediction_names,
)


def test_synthetic_passage_cannot_borrow_a_pmid():
    passage = synthetic_passage("syn:1", "v", "A synthetic sentence.", "dev")
    assert passage.kind == "synthetic"
    assert passage.source_id == "synthetic:dev"
    try:
        publication_passage("not-a-pmid", "p1", "v", "text", "PubMed")
    except ValueError:
        return
    raise AssertionError("a non-numeric PMID was accepted")


def test_retrieval_finds_the_labeled_passage():
    draw = draw_graph("dev", n=40, seed=0)
    variable = "d_severity"
    relevant = relevant_ids(draw.passages, variable)
    query = query_text(variable)
    for retriever in (TfidfRetriever(draw.passages), Bm25Retriever(draw.passages)):
        ids = [hit.passage_id for hit in retriever.query(query, 3)]
        assert recall_at_k(ids, relevant, 3) == 1.0
        assert mean_reciprocal_rank(ids, relevant) == 1.0
    vectors = hashing_embed([passage.text for passage in draw.passages])
    faiss_hits = FaissRetriever(draw.passages, vectors).query(hashing_embed([query])[0], query, 3)
    faiss_ids = [hit.passage_id for hit in faiss_hits]
    assert recall_at_k(faiss_ids, relevant, 3) == 1.0


def test_prompt_and_reader_do_not_receive_the_role_label():
    draw = draw_graph("dev", n=40, seed=0)
    decisions = classify_variables(draw, draw.passages, DevelopmentReader(), k=3)
    by_variable = {decision.variable: decision for decision in decisions}
    severity = by_variable["d_severity"]
    assert severity.role == "confounder"
    assert severity.timing == "baseline"
    assert severity.adjustment == "adjust"
    prompt = build_prompt(
        "d_severity",
        [passage for passage in draw.passages if passage.variable == "d_severity"],
    )
    assert "Allowed roles:" in prompt
    assert "correct role" not in prompt.lower()
    assert "ground truth" not in prompt.lower()


def test_association_and_bad_citations_abstain():
    reader = DevelopmentReader()
    from care_trace.evidence.corpus import Passage

    passage = Passage(
        passage_id="syn:assoc",
        source_id="synthetic:dev",
        provenance="synthetic fixture dev",
        kind="synthetic",
        text="Variable d_severity. It is associated with readmission.",
        variable="d_severity",
    )
    hit = type("Hit", (), {"passage_id": passage.passage_id})()
    decision = reader.decide("d_severity", [hit], {passage.passage_id: passage})
    assert decision.adjustment == "abstain"
    rejected = validate_payload(
        {
            "role": "confounder",
            "timing": "baseline",
            "passage_ids": ["missing"],
            "reasoning": "cited a passage that was not retrieved",
            "adjustment": "adjust",
        },
        retrieved_ids=set(),
        variable="d_severity",
    )
    assert rejected.role == "confounder"
    assert rejected.passage_ids == ("missing",)
    assert rejected.citation_ok is False
    assert rejected.rejection == "incorrect citation identifiers"
    assert rejected.model_adjustment == "adjust"


def test_prediction_screen_keeps_the_proxy_and_incorrect_evidence_changes_the_set():
    draw = draw_graph("dev", n=400, seed=1)
    selected = prediction_names(draw, 0.35)
    assert "d_proxy" in selected
    assert "d_noise" not in selected
    correct = accepted_names(classify_variables(draw, draw.passages, DevelopmentReader(), 3))
    wrong = accepted_names(
        classify_variables(draw, incorrect_passages(draw), DevelopmentReader(), 3)
    )
    assert "d_severity" in correct and "d_note" not in correct
    assert "d_note" in wrong


def test_oracle_beats_demographics_on_one_dev_draw():
    from care_trace.evidence.selection import fit_arm

    draw = draw_graph("dev", n=400, seed=2)
    oracle = fit_arm(draw, ["d_severity", "d_comorbidity"], n_splits=4, seed=0, clip=0.001)
    demographics = fit_arm(draw, ["d_age", "d_sex"], n_splits=4, seed=0, clip=0.001)
    assert oracle["abs_error"] < demographics["abs_error"]


def test_qwen8b_refuses_cpu_and_a_4gb_card(monkeypatch):
    try:
        assert_qwen8b_device("cpu")
    except RuntimeError:
        pass
    else:
        raise AssertionError("CPU was accepted for Qwen3-8B")

    class Props:
        total_memory = 4 * 1024**3
        name = "RTX 3050"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: Props())
    try:
        assert_qwen8b_device("cuda")
    except RuntimeError as exc:
        assert "3050" in str(exc)
    else:
        raise AssertionError("a 4 GiB card was accepted")
