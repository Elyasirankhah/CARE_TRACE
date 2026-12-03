"""Held-out estimation and the frozen development audit. No model weights."""

import json

import numpy as np

from care_trace.evidence.development_audit import audit
from care_trace.evidence.heldout_estimation import fit_draw
from care_trace.evidence.revised_cases import development_cases, heldout_cases
from care_trace.evidence.revised_controls import control_passages
from care_trace.evidence.revised_policy import FROZEN_FAILURE_POLICY, finalize, parse_completion
from care_trace.evidence.revised_score import primary_role_table
from care_trace.evidence.revised_simulation import TARGET_ATE, draw_graph, names_for
from care_trace.run_milestone5 import PROTECTED, run
from care_trace.run_milestone5_heldout_llm import cache_from_completions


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


def test_primary_macro_f1_uses_every_case_and_counts_truncation_as_failure():
    cases = development_cases()[:2]
    records = [
        {
            "case_id": cases[0].case_id,
            "generated_role": cases[0].true_role,
            "json_valid": True,
            "truncated": False,
        },
        {
            "case_id": cases[1].case_id,
            "generated_role": cases[1].true_role,
            "json_valid": True,
            "truncated": True,
        },
    ]
    table = primary_role_table(records, cases)
    assert table["n_primary"] == 2
    assert table["n_archived_macro_f1"] == 2
    assert table["primary_role_accuracy"] == 0.5
    assert table["archived_macro_f1"] > table["primary_macro_f1"]


def test_qwen_oracle_miss_is_one_adjustment_target():
    payload = audit()
    qwen = next(model for model in payload["models"] if model["name"] == "qwen3-235b-awq")
    oracle = qwen["arms"]["oracle_passages"]["primary"]
    assert oracle["n_primary"] == 40
    assert oracle["n_archived_macro_f1"] < 40
    misses = qwen["oracle_adjustment_misses"]
    assert len(misses) == 1
    assert misses[0]["true_role"] in {"confounder", "outcome_predictor"}
    assert qwen["file_quantization"] == "awq"
    assert qwen["revision"]
    assert payload["exclusions"]["mistral-small-3.2-24b"]
    assert payload["exclusions"]["multi_gpu"]


def test_failure_policy_keeps_invalid_json_in_the_denominator():
    assert FROZEN_FAILURE_POLICY["drop_failed_cases"] is False
    case = next(item for item in development_cases() if item.true_role == "confounder")
    parsed = parse_completion("{not json", True)
    record = finalize(case, "oracle_passages", parsed, case.supporting_ids())
    table = primary_role_table([record], (case,))
    assert record.final_adjustment == "abstain"
    assert table["n_primary"] == 1
    assert table["primary_role_accuracy"] == 0.0


def test_conflicting_citation_blocks_adjustment_and_keeps_the_role():
    case = next(item for item in heldout_cases() if item.true_role == "confounder")
    shown = control_passages([case], "conflicting")[case.case_id]
    conflict = next(passage for passage in shown if passage.passage_id.startswith("conflict-"))
    assert conflict.passage_id not in case.supporting_ids()
    parsed = parse_completion(_json("confounder", "baseline", "adjust", [conflict.passage_id]), False)
    record = finalize(case, "conflicting", parsed, {passage.passage_id for passage in shown})
    assert record.generated_role == "confounder"
    assert record.final_adjustment == "do_not_adjust"
    insufficient = control_passages([case], "insufficient")[case.case_id]
    assert insufficient[0].supports is False
    assert "cargo" in insufficient[0].text or "warehouse" in insufficient[0].text


def test_pretreatment_is_not_the_efficient_set_and_the_leak_is_post_treatment():
    draw = draw_graph("arrival_leak", 200, 0)
    pretreatment = set(names_for(draw, "full_pretreatment"))
    efficient = set(names_for(draw, "oracle_efficient"))
    assert efficient < pretreatment
    assert "h03" in pretreatment and "h03" not in efficient
    assert "h04" in pretreatment and "h04" not in efficient
    assert "post_decision_echo" not in pretreatment
    assert draw.factors["post_decision_echo"].timing == "post_treatment"
    assert abs(draw.ate - TARGET_ATE) < 1e-8
    other = draw_graph("face_sheet_clock", 200, 0)
    assert abs(other.ate - TARGET_ATE) < 1e-8


def test_treatment_lasso_can_drop_a_noise_column():
    from care_trace.evidence.heldout_estimation import _sparse

    rng = np.random.default_rng(0)
    signal = rng.normal(size=400)
    noise = rng.normal(size=400)
    treatment = rng.binomial(1, 1.0 / (1.0 + np.exp(-2.0 * signal)))
    chosen = _sparse(np.column_stack([signal, noise]), treatment, ["signal", "noise"], "treatment")
    assert "signal" in chosen
    assert "noise" not in chosen


def test_selection_receives_training_rows_and_the_leak_is_not_pretreatment():
    import care_trace.evidence.heldout_estimation as estimation

    seen = []
    original = estimation._choose

    def wrapped(draw, pool, x_train, t_train, y_train, select):
        seen.append(len(y_train))
        return original(draw, pool, x_train, t_train, y_train, select)

    estimation._choose = wrapped
    try:
        draw = draw_graph("arrival_leak", 400, 1)
        rows = fit_draw(draw, n_splits=2, seed=1, clip=0.001)
    finally:
        estimation._choose = original
    assert seen
    assert max(seen) < draw.n
    prediction = next(row for row in rows if row["arm"] == "prediction" and row["estimator"] == "aipw")
    pretreatment = next(row for row in rows if row["arm"] == "full_pretreatment" and row["estimator"] == "aipw")
    efficient = next(row for row in rows if row["arm"] == "oracle_efficient" and row["estimator"] == "aipw")
    assert prediction["status"] == "ok"
    assert "post_decision_echo" in prediction["selected"]
    assert "post_decision_echo" not in pretreatment["selected"]
    assert pretreatment["instrument_inclusion"] == 1.0
    assert efficient["instrument_inclusion"] == 0.0
    assert {row["truth"] for row in rows} == {TARGET_ATE}


def test_heldout_runner_refuses_all_of_us_and_protected_names():
    try:
        run({"read_all_of_us": True})
    except RuntimeError as exc:
        assert "All of Us" in str(exc)
    else:
        raise AssertionError("All of Us should be refused")
    assert "milestone4_extended_results.json" in PROTECTED
    payload = run(
        {
            "graphs": ["face_sheet_clock"],
            "sample_sizes": [80],
            "seed_count": 2,
            "n_splits": 2,
            "clip": 0.001,
            "read_all_of_us": False,
        }
    )
    assert payload["llm_arms"] == "pending_one_b200"
    assert payload["model_ranking_by_ate"] is False
    face = payload["summaries"]["face_sheet_clock"]["80"]
    assert "double_lasso" in face
    assert "ipw" in face["oracle_efficient"]


def test_embedding_ids_stay_attached_and_generation_loads_one_model():
    from care_trace.run_milestone5_heldout_llm import generate, supplied

    try:
        generate(["gpt-oss-120b", "qwen3-235b-awq"])
    except SystemExit as exc:
        assert "one model" in str(exc)
    else:
        raise AssertionError("two models should be refused")
    cases = heldout_cases()
    rankings = {"qwen_embedding": {case.case_id: ["shown-passage"] for case in cases}}
    table = supplied(cases, rankings)
    assert table["h01"]["qwen_embedding"] == {"shown-passage"}


def test_cached_invalid_json_is_kept_and_does_not_adjust():
    case = next(item for item in heldout_cases() if item.case_id == "h01")
    completions = {
        "gpt-oss-120b": {
            "oracle_passages": {
                case.case_id: {"text": "{not json", "truncated": True},
            }
        }
    }
    cache = cache_from_completions(completions, heldout_cases())
    assert cache["repeated_inference"] is False
    assert any(row["case_id"] == "h01" and row["json_valid"] is False for row in cache["records"])
    assert "h01" not in cache["adjustment_sets"]["arrival_clock"]["gpt-oss-120b__oracle_passages"]
