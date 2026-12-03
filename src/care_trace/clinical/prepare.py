"""Map PubMed passages onto the notebook features and prepare the fixed estimand.

BM25 runs here. Embedding rankings are filled when the 0.6B embedder is run.
Language-model completions are not invented. No adjustment set is marked validated.
"""

from __future__ import annotations

import json
from pathlib import Path

from care_trace.clinical import VALIDATED_CAUSAL_ESTIMATE
from care_trace.clinical.features import (
    arm_a_features,
    arm_b_features,
    arm_b_sdoh_features,
    clinical_features,
    time_varying_features,
)
from care_trace.evidence.corpus import Passage, publication_passage
from care_trace.evidence.retrieve import Bm25Retriever
from care_trace.evidence.revised_cases import EvidencePassage, VariableCase
from care_trace.evidence.revised_policy import finalize, no_retrieval_prompt, parse_completion, retrieval_prompt

PRIMARY_MODEL = "gpt-oss-120b"
SECONDARY_MODEL = "qwen3-235b-awq"
RETRIEVAL_ARMS = ("no_retrieval", "bm25", "qwen_embedding")
TOP_K = 3

ESTIMAND = {
    "design": "longitudinal_incremental_propensity",
    "source": "CARE_TRACE_01_Cohort.ipynb Step 21, with the known-effect check in Step 23",
    "population": "Hospitalized traumatic brain injury cohort already built in that notebook. Adults are flagged and are not dropped.",
    "horizon_days": 30,
    "grace_end_day": 3,
    "deltas": [0.5, 1.0, 2.0],
    "primary_contrast": "Thirty-day risk under delta 2 minus the risk under delta 1. Delta 1 is observed practice.",
    "outcome": "first recorded readmission or death through day 30",
    "daily_treatment": "init_today on decision days 0 through 3, among patients not yet started and not yet discharged",
    "static_point_treatment": "early_rehab_3d is the notebook's descriptive indicator. It is not the Cell 23 estimand.",
    "static_ipw_aipw": "Not used. A valid static design was not established for this intervention.",
    "time_varying_role": "Lagged in-hospital columns may enter POLICY_TV and CENSOR_TV only. They are not baseline confounders.",
    "same_estimand_across_methods": True,
}


def passages_from_records(records: list[dict]) -> list[Passage]:
    rows = []
    for record in records:
        pmid = str(record.get("pmid", "")).strip()
        text = str(record.get("abstract") or "").strip()
        if not pmid.isdigit() or not text:
            continue
        title = str(record.get("title") or "").strip()
        year = str(record.get("year") or "").strip()
        body = f"{title} ({year}).\n{text}" if title else text
        rows.append(
            publication_passage(
                pmid,
                f"pmid{pmid}",
                "literature",
                body,
                str(record.get("provenance") or f"PubMed PMID {pmid}"),
            )
        )
    return rows


def rank_bm25(features, passages: list[Passage], k: int = TOP_K) -> dict[str, list[str]]:
    if not passages:
        return {feature.feature_id: [] for feature in features}
    retriever = Bm25Retriever(passages)
    ranked = {}
    for feature in features:
        hits = retriever.query(_query(feature), k, bonus=False)
        ranked[feature.feature_id] = [hit.passage_id for hit in hits]
    return ranked


def analysis_plan(rankings: dict[str, dict[str, list[str]]]) -> dict:
    features = clinical_features()
    return {
        "protocol": "clinical-application-v1",
        "synthetic_experiments_frozen": True,
        "validated_causal_estimate": VALIDATED_CAUSAL_ESTIMATE,
        "human_review_required": False,
        "participant_rows_read": False,
        "primary_model": PRIMARY_MODEL,
        "secondary_model": SECONDARY_MODEL,
        "retrieval": list(RETRIEVAL_ARMS),
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "estimand": ESTIMAND,
        "conventional_adjustment_sets": {
            "demographics": list(arm_a_features()),
            "full_clinical": list(arm_b_features()),
            "full_clinical_plus_surveys": list(arm_b_sdoh_features()),
        },
        "design_columns_kept_with_every_set": ["admission_to_index_days", "day_category"],
        "lasso": {
            "pool": list(arm_b_features()),
            "treatment_penalty_C": 0.2,
            "outcome_penalty_alpha": 0.02,
            "double_selection": "union of the initiation LASSO and the person-level 30-day event LASSO",
            "post_treatment_pool": False,
        },
        "care_trace_adjustment": {
            "source": "automatic include labels on baseline columns only",
            "arms": list(RETRIEVAL_ARMS),
            "primary_model": PRIMARY_MODEL,
            "secondary_model": SECONDARY_MODEL,
            "unresolved_variables_remain_listed": True,
            "validated_causal_estimate": False,
            "description": "Lagged in-hospital columns are removed by the chart clock even if a model marks them include. The remaining columns are an analysis set, not a validated causal adjustment set.",
        },
        "estimators": {
            "primary": "Incremental propensity weights for delta 2 and delta 1, multiplied by the natural censoring weights already built in Step 22, then weighted_risk_curve through day 30.",
            "notebook_references_left_unchanged": ["POLICY_B", "POLICY_TV", "CENSOR_B", "CENSOR_TV"],
            "static_aipw_substituted": False,
            "not_run_in_this_environment": True,
        },
        "cate_gate": {
            "contrast": "The same delta-2 versus delta-1 thirty-day risk difference.",
            "conditioning": "Baseline columns only. Lagged in-hospital columns are not stratifiers.",
            "groups": [
                "age_at_admission bands under 45, 45 to 64, and 65 or older",
                "any of the nine pre-admission comorbidities",
                "prior_inpatient_365 greater than 0",
            ],
            "thesis_direction": "Group-specific effects of the clinical intervention. This is not a static X-learner on early_rehab_3d.",
            "estimated_here": False,
        },
        "features": [
            {
                "feature_id": feature.feature_id,
                "group": feature.group,
                "timing": feature.timing,
                "bm25": rankings.get("bm25", {}).get(feature.feature_id, []),
                "qwen_embedding": rankings.get("qwen_embedding", {}).get(feature.feature_id, []),
            }
            for feature in features
        ],
        "time_varying_feature_ids": list(time_varying_features()),
        "n_features": len(features),
    }


def prompt_manifest(passages: list[Passage], rankings: dict[str, dict[str, list[str]]]) -> dict:
    library = {passage.passage_id: passage for passage in passages}
    prompts = []
    for feature in clinical_features():
        case = _case(feature)
        for arm in RETRIEVAL_ARMS:
            shown = []
            if arm == "no_retrieval":
                text = no_retrieval_prompt(case)
            else:
                for passage_id in rankings.get(arm, {}).get(feature.feature_id, []):
                    passage = library.get(passage_id)
                    if passage is None:
                        continue
                    shown.append(EvidencePassage(passage.passage_id, passage.text, True))
                if not shown:
                    continue
                text = retrieval_prompt(case, shown)
            for model in (PRIMARY_MODEL, SECONDARY_MODEL):
                prompts.append(
                    {
                        "model": model,
                        "arm": arm,
                        "feature_id": feature.feature_id,
                        "shown_passage_ids": [item.passage_id for item in shown],
                        "prompt": text,
                    }
                )
    return {
        "protocol": "clinical-application-v1",
        "primary_model": PRIMARY_MODEL,
        "secondary_model": SECONDARY_MODEL,
        "n_prompts": len(prompts),
        "prompts_were_not_retuned": True,
        "prompts": prompts,
    }


def clinical_label(record: dict, shown_ids: set[str], arm: str = "bm25") -> str:
    """Include, exclude, or unresolved. A retrieval citation must be one of the shown PMIDs."""
    if record.get("truncated") or not record.get("json_valid"):
        return "unresolved"
    role = record.get("generated_role")
    if role in {None, "", "unknown"} or record.get("final_adjustment") == "abstain":
        return "unresolved"
    if arm != "no_retrieval":
        cited = set(record.get("generated_citations") or [])
        if not cited or not cited <= shown_ids:
            return "unresolved"
    if record.get("known_timing") != "baseline":
        return "exclude"
    if record.get("final_adjustment") == "adjust" and role in {"confounder", "outcome_predictor"}:
        return "include"
    return "exclude"


def baseline_decision_set(labels: dict[str, str]) -> dict:
    """Keep lagged columns out of the baseline adjustment set."""
    timing = {feature.feature_id: feature.timing for feature in clinical_features()}
    selected, excluded, unresolved, clock = [], [], [], []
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
        "human_review_required": False,
    }


def adjustment_from_labels(labels: dict[str, str]) -> dict:
    included = [name for name, label in labels.items() if label == "include"]
    unresolved = [name for name, label in labels.items() if label == "unresolved"]
    return {
        "included": included,
        "unresolved": unresolved,
        "excluded": [name for name, label in labels.items() if label == "exclude"],
        "incomplete": bool(unresolved),
        "validated_causal_estimate": False,
        "human_review_required": False,
    }


def _ready(names: tuple[str, ...], source: str) -> dict:
    return {
        "status": "ready",
        "source": source,
        "selected": list(names),
        "excluded": [],
        "unresolved": [],
        "validated_causal_estimate": False,
    }


def _pending_fit(source: str) -> dict:
    return {
        "status": "fit_in_the_authorized_notebook",
        "source": source,
        "selected": [],
        "excluded": [],
        "unresolved": [],
        "validated_causal_estimate": False,
    }


def _pending_model(arm: str) -> dict:
    return {
        "status": "pending_model_responses",
        "arm": arm,
        "selected": [],
        "excluded": [],
        "unresolved": [],
        "validated_causal_estimate": False,
    }


def _set_name(model: str, arm: str) -> str:
    short = "gpt_oss_120b" if model == PRIMARY_MODEL else "qwen3_235b"
    if arm == "no_retrieval":
        return f"unaided_{short}"
    if arm == "bm25":
        return f"care_trace_{short}_bm25"
    return f"care_trace_{short}_embedding"


def adjustment_catalog() -> dict:
    """Named analysis sets. Language-model columns stay empty until responses exist."""
    return {
        "protocol": "clinical-application-v1",
        "validated_causal_estimate": False,
        "human_review_required": False,
        "participant_rows_read": False,
        "estimand": ESTIMAND["primary_contrast"],
        "design_columns_kept_with_every_set": ["admission_to_index_days", "day_category"],
        "excluded_from_every_baseline_set": list(time_varying_features()),
        "sets": {
            "demographics": _ready(arm_a_features(), "ARM_A_FEATURES"),
            "full_clinical": _ready(arm_b_features(), "ARM_B_FEATURES, the baseline portion of POLICY_B"),
            "full_clinical_plus_surveys": _ready(arm_b_sdoh_features(), "ARM_B_FEATURES plus the five pre-admission surveys"),
            "lasso": _pending_fit("initiation LASSO, C=0.2, baseline columns only"),
            "double_lasso": _pending_fit("union of the initiation LASSO and the 30-day event LASSO, alpha=0.02"),
            "unaided_gpt_oss_120b": _pending_model("no_retrieval"),
            "unaided_qwen3_235b": _pending_model("no_retrieval"),
            "care_trace_gpt_oss_120b_bm25": _pending_model("bm25"),
            "care_trace_qwen3_235b_bm25": _pending_model("bm25"),
            "care_trace_gpt_oss_120b_embedding": _pending_model("qwen_embedding"),
            "care_trace_qwen3_235b_embedding": _pending_model("qwen_embedding"),
        },
    }


def sets_from_raw(records: list[dict]) -> dict:
    """Turn stored model text into baseline sets. Does not call a model."""
    features = {feature.feature_id: feature for feature in clinical_features()}
    grouped: dict[tuple[str, str], dict[str, str]] = {}
    preserved = []
    for record in records:
        feature = features[record["feature_id"]]
        shown = set(record.get("shown_passage_ids") or [])
        parsed = parse_completion(record.get("raw_text") or "", bool(record.get("truncated")))
        case = VariableCase(
            case_id=feature.feature_id,
            split="clinical",
            display_name=feature.display_name,
            description=feature.description,
            known_timing=feature.timing,
            true_role="unspecified",
            passages=tuple(EvidencePassage(passage_id, "", True) for passage_id in sorted(shown)),
        )
        decision = finalize(case, record["arm"], parsed, shown)
        label_input = {
            "truncated": decision.truncated,
            "json_valid": decision.json_valid,
            "generated_role": decision.generated_role,
            "generated_citations": list(decision.generated_citations),
            "known_timing": feature.timing,
            "final_adjustment": decision.final_adjustment,
        }
        label = clinical_label(label_input, shown, record["arm"])
        grouped.setdefault((record["model"], record["arm"]), {})[feature.feature_id] = label
        preserved.append(
            {
                "model": record["model"],
                "arm": record["arm"],
                "feature_id": feature.feature_id,
                "shown_passage_ids": sorted(shown),
                "raw_text": record.get("raw_text") or "",
                "truncated": bool(record.get("truncated")),
                "generated_role": decision.generated_role,
                "generated_citations": list(decision.generated_citations),
                "final_adjustment": decision.final_adjustment,
                "label": label,
            }
        )
    named = {}
    for (model, arm), labels in grouped.items():
        named[_set_name(model, arm)] = baseline_decision_set(labels)
    return {
        "protocol": "clinical-application-v1",
        "validated_causal_estimate": False,
        "records": preserved,
        "sets": named,
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _query(feature) -> str:
    specific = f"{feature.display_name}. {feature.description}"
    return (
        f"{specific} {specific} "
        "traumatic brain injury early rehabilitation 30-day readmission or death. "
        f"Chart clock: {feature.clock_phrase()}."
    )


def _case(feature) -> VariableCase:
    return VariableCase(
        case_id=feature.feature_id,
        split="clinical",
        display_name=feature.display_name,
        description=feature.description,
        known_timing=feature.timing,
        true_role="unspecified",
        passages=(),
    )
