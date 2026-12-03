"""Milestone 6 freeze: six families, four policies, unchanged prompts."""

from __future__ import annotations

import pytest

from care_trace.evidence.milestone6_cases import cases_by_graph, milestone6_cases
from care_trace.evidence.milestone6_policy import apply_policy, reliability_label, scripted_labels
from care_trace.evidence.milestone6_simulation import FAMILIES, FROZEN_SPEC, draw_family, pretreatment_names
from care_trace.evidence.revised_cases import FORBIDDEN_TOKENS, development_cases, heldout_cases
from care_trace.evidence.revised_policy import no_retrieval_prompt
from care_trace.evidence.revised_simulation import names_for
from care_trace.run_milestone5_heldout_llm import QWEN_DECODING as M5_DECODING
from care_trace.run_milestone6 import PROTECTED, run
from care_trace.run_milestone6_llm import PRIMARY_MODELS, QWEN_DECODING, prompts


def test_six_families_are_new_and_disjoint():
    assert len(FAMILIES) == 6
    cases = milestone6_cases()
    ids = [case.case_id for case in cases]
    assert len(ids) == len(set(ids)) == 28
    occupied = {case.case_id for case in development_cases()} | {case.case_id for case in heldout_cases()}
    assert not set(ids) & occupied
    grouped = cases_by_graph()
    assert set(grouped) == set(FAMILIES)
    seen = []
    for graph in FAMILIES:
        seen.extend(case.case_id for case in grouped[graph])
    assert seen == ids


def test_passages_hide_role_names_and_use_the_frozen_prompt():
    for case in milestone6_cases():
        text = case.model_facing_text()
        for token in FORBIDDEN_TOKENS:
            assert token not in text
        assert prompts([case])[case.case_id]["no_retrieval"] == no_retrieval_prompt(case)


def test_linear_families_have_total_effect_one_and_the_curve_varies():
    for graph in FAMILIES:
        family = draw_family(graph, 200, 0)
        if graph == "response_curve":
            assert family.cate_varies
            assert family.individual_effects.std() > 0.2
            assert abs(family.draw.ate - family.individual_effects.mean()) < 1e-8
            assert abs(family.draw.ate - 1.0) > 1e-6
        else:
            assert abs(family.draw.ate - 1.0) < 1e-8
            assert family.individual_effects.std() < 1e-8


def test_structures_match_the_frozen_spec():
    ward = draw_family("ward_panel", 80, 1).draw
    assert {name for name, factor in ward.factors.items() if factor.role == "confounder"} == {"v01", "v02", "v03"}
    assert not any(factor.role in {"instrument", "collider", "mediator"} for factor in ward.factors.values())
    index = draw_family("index_collider", 80, 1).draw
    assert "v12" in index.factors
    assert not any(name.startswith("latent") for name in index.factors)
    transfer = draw_family("transfer_path", 80, 1).draw
    assert "v16" not in pretreatment_names(transfer)
    assert "v17" not in pretreatment_names(transfer)
    mixed = draw_family("mixed_board", 80, 1).draw
    assert mixed.factors["v23"].role == "collider"
    assert mixed.factors["v19"].timing == "baseline"
    assert mixed.factors["v21"].timing == "baseline"
    assert FROZEN_SPEC["ward_panel"]["full_pretreatment_appropriate"]
    assert FROZEN_SPEC["transfer_path"]["full_pretreatment_appropriate"]
    assert FROZEN_SPEC["response_curve"]["full_pretreatment_appropriate"]
    assert not FROZEN_SPEC["index_collider"]["full_pretreatment_appropriate"]
    assert FROZEN_SPEC["response_curve"]["cate_analysis_performed"] is False


def test_three_way_labels_and_four_policies():
    assert reliability_label({"arm": "oracle_passages", "truncated": True, "json_valid": True, "final_adjustment": "adjust"}) == "unresolved"
    assert reliability_label({"arm": "conflicting", "truncated": False, "json_valid": True, "generated_role": "confounder", "final_adjustment": "adjust", "citation_status": "supported"}) == "unresolved"
    assert reliability_label({"arm": "insufficient", "truncated": False, "json_valid": False, "final_adjustment": "abstain"}) == "unresolved"
    assert reliability_label({"arm": "oracle_passages", "truncated": False, "json_valid": True, "generated_role": "confounder", "final_adjustment": "adjust", "citation_status": "supported"}) == "include"
    assert reliability_label({"arm": "oracle_passages", "truncated": False, "json_valid": True, "generated_role": "instrument", "final_adjustment": "do_not_adjust", "citation_status": "supported"}) == "exclude"
    assert reliability_label({"arm": "bm25", "truncated": False, "json_valid": True, "generated_role": "confounder", "final_adjustment": "do_not_adjust", "citation_status": "empty"}) == "unresolved"

    draw = draw_family("index_collider", 80, 2).draw
    labels = scripted_labels("index_collider", "unresolved_risky")
    assert labels["v12"] == "unresolved"
    assert labels["v10"] == "include"
    original, original_meta = apply_policy(draw, labels, "original")
    aware, aware_meta = apply_policy(draw, labels, "reliability_aware")
    retained, _retained_meta = apply_policy(draw, labels, "retain_unresolved")
    fallback, fallback_meta = apply_policy(draw, labels, "full_pretreatment_fallback")
    assert "v12" not in original
    assert original == aware
    assert aware_meta["incomplete"] and not aware_meta["validated_causal_estimate"]
    assert not original_meta["incomplete"]
    assert "v12" in retained
    assert fallback_meta["fell_back_to_full_pretreatment"]
    assert fallback == names_for(draw, "full_pretreatment")

    mediator = scripted_labels("transfer_path", "unresolved_risky")
    assert mediator["v16"] == "unresolved"
    transfer = draw_family("transfer_path", 80, 2).draw
    kept, kept_meta = apply_policy(transfer, mediator, "retain_unresolved")
    replaced, replaced_meta = apply_policy(transfer, mediator, "full_pretreatment_fallback")
    assert "v16" not in kept
    assert not replaced_meta["fell_back_to_full_pretreatment"]
    assert kept == replaced


def test_decoding_and_model_list_stay_frozen():
    assert QWEN_DECODING == M5_DECODING
    assert PRIMARY_MODELS == ("gpt-oss-120b", "qwen3-235b-awq")
    assert "milestone5_heldout_cpu.json" in PROTECTED
    assert "milestone6_cpu.json" not in PROTECTED
    with pytest.raises(RuntimeError):
        run({"read_all_of_us": True})
