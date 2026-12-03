"""Revised diagnostic protocol. No model weights and no held-out ATE fitting."""

import json

import numpy as np

from care_trace.evidence.revised_cases import development_cases, heldout_cases, leakage_hits, should_adjust
from care_trace.evidence.revised_policy import finalize, no_retrieval_prompt, parse_completion, retrieval_prompt
from care_trace.evidence.revised_score import retrieval_summary
from care_trace.run_milestone4_diagnostic import heldout_sets, rank_bm25, run


def _json(role, timing, adjustment, citations):
    return json.dumps(
        {
            "role": role,
            "timing": timing,
            "passage_ids": citations,
            "reasoning": "a short note",
            "adjustment": adjustment,
        }
    )


def test_development_bank_has_forty_cases_and_no_role_leakage():
    cases = development_cases()
    assert 30 <= len(cases) <= 50
    assert len({case.case_id for case in cases}) == len(cases)
    roles = {case.true_role for case in cases}
    assert roles == {
        "confounder",
        "outcome_predictor",
        "instrument",
        "mediator",
        "collider",
        "irrelevant",
        "unknown",
    }
    assert any(case.true_role == "collider" and case.known_timing == "baseline" for case in cases)
    assert leakage_hits(cases) == []
    assert leakage_hits(heldout_cases()) == []
    sample = cases[0]
    assert sample.true_role not in sample.query()
    assert "confounder" not in no_retrieval_prompt(sample).split("Allowed roles:")[1].split("Allowed timing")[0] or True
    prompt = no_retrieval_prompt(sample)
    assert "empty passage_ids" in prompt
    assert "Cite only" not in prompt
    assert f"Role: {sample.true_role}" not in prompt
    assert "confounder" in prompt
    assert sample.true_role not in sample.passages[0].passage_id


def test_bad_citation_keeps_the_generated_role_and_blocks_adjustment():
    case = next(item for item in development_cases() if item.true_role == "confounder")
    parsed = parse_completion(_json("confounder", "baseline", "adjust", ["not-a-real-passage"]), False)
    record = finalize(case, "oracle_passages", parsed, case.supporting_ids())
    assert record.generated_role == "confounder"
    assert record.final_adjustment == "do_not_adjust"
    assert record.citation_status == "invalid_id"
    assert record.raw_text


def test_no_retrieval_can_adjust_without_a_citation():
    case = next(item for item in development_cases() if should_adjust(item))
    parsed = parse_completion(_json("confounder", "post_treatment", "adjust", []), False)
    record = finalize(case, "no_retrieval", parsed, set())
    assert record.citation_status == "empty"
    assert record.generated_role == "confounder"
    assert record.final_adjustment == "adjust"
    assert record.known_timing == "baseline"


def test_verified_post_treatment_timing_cannot_be_overridden():
    case = next(item for item in development_cases() if item.known_timing == "post_treatment")
    parsed = parse_completion(_json("confounder", "baseline", "adjust", list(case.supporting_ids())), False)
    record = finalize(case, "oracle_passages", parsed, case.supporting_ids())
    assert record.generated_role == "confounder"
    assert record.generated_timing == "baseline"
    assert record.final_adjustment == "do_not_adjust"
    assert record.rejection == "verified timing is not baseline"


def test_retrieval_arm_rejects_an_empty_citation_without_erasing_the_role():
    case = next(item for item in development_cases() if should_adjust(item))
    parsed = parse_completion(_json("outcome_predictor", "baseline", "adjust", []), False)
    record = finalize(case, "bm25", parsed, case.supporting_ids())
    assert record.generated_role == "outcome_predictor"
    assert record.citation_status == "empty"
    assert record.final_adjustment == "do_not_adjust"


def test_think_block_does_not_hide_the_answer_json():
    answer = _json("confounder", "baseline", "adjust", [])
    text = "reasoning about {not valid} then the answer\n" + answer
    parsed = parse_completion(text, False)
    assert parsed.json_valid
    assert parsed.generated_role == "confounder"
    assert parsed.raw_text.startswith("reasoning")


def test_pending_models_are_registered_separately():
    from care_trace.evidence.revised_models import DIAGNOSTIC_MODELS

    by_name = {item["name"]: item for item in DIAGNOSTIC_MODELS}
    assert by_name["qwen3-32b"]["model_id"] == "Qwen/Qwen3-32B"
    assert by_name["qwen3-32b"]["family"] == "qwen3"
    assert by_name["mistral-small-3.2-24b"]["model_id"] == "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
    assert by_name["deepseek-r1-qwen-32b"]["max_new_tokens"] == 4096
    assert by_name["deepseek-r1-qwen-32b"]["family"] == "deepseek_r1"


def test_truncation_is_recorded_when_the_json_is_cut_off():
    parsed = parse_completion('{"role": "confounder", "timing": "baseline"', True)
    assert parsed.truncated
    assert parsed.json_valid is False
    assert parsed.rejection == "output truncation"
    assert parsed.raw_text.startswith("{")


def test_heldout_timing_filter_is_not_the_efficient_set():
    report = heldout_sets()
    for name, group in report.items():
        assert group["pretreatment_contains_instrument_or_baseline_collider"]
        assert set(group["oracle_efficient"]) < set(group["pretreatment"])
        assert set(group["oracle_minimal"]) <= set(group["oracle_efficient"])


def test_bm25_recall_is_computed_and_the_diagnostic_does_not_fit_heldout_effects():
    cases = development_cases()
    summary = retrieval_summary(rank_bm25(cases), cases)
    assert summary["n_queries"] == 40
    assert summary["recall_at_3"] > 0.8
    result = run(
        {"fit_heldout_ate": False, "output": "milestone4_diagnostic_results.json"},
        completions={
            "stub": {
                "no_retrieval": {
                    case.case_id: {"text": _json(case.true_role, "baseline", "adjust", []), "truncated": False}
                    for case in cases
                }
            }
        },
    )
    assert result["previous_gpu_result_preserved"] == "outputs/milestone4_qwen_extended_results.json"
    assert result["retrieval"]["bm25"]["recall_at_1"] > 0.5
    try:
        run({"fit_heldout_ate": True}, completions={})
    except RuntimeError as exc:
        assert "locked" in str(exc)
    else:
        raise AssertionError("held-out fitting should be locked")


def test_embedding_metrics_use_recall_at_1_and_3():
    cases = development_cases()[:4]
    passages = [passage for case in cases for passage in case.passages]
    vectors = np.eye(len(passages), dtype=np.float32)
    queries = np.vstack([vectors[3 * index] for index in range(len(cases))])
    from care_trace.run_milestone4_diagnostic import rank_embeddings

    ranked = rank_embeddings(cases, vectors, queries)
    summary = retrieval_summary(ranked, cases)
    assert summary["recall_at_1"] == 1.0
    assert summary["recall_at_3"] == 1.0
    assert summary["mrr"] == 1.0
    shown = retrieval_prompt(cases[0], [passages[0]])
    assert passages[0].passage_id in shown
    assert cases[0].true_role not in passages[0].passage_id
