"""Three-way labels and the four Milestone 6 adjustment policies.

Frozen before Milestone 6 inference. Unresolved is not coded as irrelevant.
Policy B reports an estimate and marks it incomplete. It is not a validated
causal estimate. Policy C keeps unresolved baseline variables and is not
assumed to be safe. Policy D replaces the set only when a baseline variable
is unresolved.
"""

from __future__ import annotations

from care_trace.evidence.milestone6_cases import cases_by_graph
from care_trace.evidence.milestone6_simulation import FROZEN_SPEC, pretreatment_names
from care_trace.evidence.revised_simulation import RevisedDraw

POLICIES = (
    "original",
    "reliability_aware",
    "retain_unresolved",
    "full_pretreatment_fallback",
)
LABELS = ("include", "exclude", "unresolved")
SCRIPTED_PATTERNS = (
    "correct",
    "unresolved_confounder",
    "unresolved_risky",
)


def reliability_label(record: dict) -> str:
    """Map one cached completion to include, exclude, or unresolved.

    Insufficient and conflicting evidence are unresolved even when the JSON
    parses, because those passages were built not to identify the role.
    A supported citation on the other retrieval arms can still be include
    or exclude. Post-treatment timing that the chart clock has already
    turned into do_not_adjust is exclude, not unresolved.
    """
    arm = record.get("arm", "")
    if arm in {"insufficient", "conflicting"}:
        return "unresolved"
    if record.get("truncated") or not record.get("json_valid"):
        return "unresolved"
    role = record.get("generated_role")
    if role in {None, "", "unknown"} or record.get("final_adjustment") == "abstain":
        return "unresolved"
    if arm != "no_retrieval" and record.get("citation_status") not in {None, "supported"}:
        return "unresolved"
    if record.get("final_adjustment") == "adjust":
        return "include"
    return "exclude"


def scripted_labels(graph: str, pattern: str) -> dict[str, str]:
    if pattern not in SCRIPTED_PATTERNS:
        raise ValueError(pattern)
    spec = FROZEN_SPEC[graph]
    labels = {}
    for case in cases_by_graph()[graph]:
        if case.known_timing == "baseline" and case.true_role in {"confounder", "outcome_predictor"}:
            labels[case.case_id] = "include"
        else:
            labels[case.case_id] = "exclude"
    if pattern == "unresolved_confounder":
        labels[spec["probe_confounder"]] = "unresolved"
    elif pattern == "unresolved_risky":
        labels[spec["probe_risky"]] = "unresolved"
    return labels


def apply_policy(draw: RevisedDraw, labels: dict[str, str], policy: str) -> tuple[list[str], dict]:
    if policy not in POLICIES:
        raise ValueError(policy)
    clinical = [name for name in draw.factors if name not in {"age", "sex"}]
    included = [name for name in clinical if labels.get(name) == "include"]
    unresolved = [name for name in clinical if labels.get(name) == "unresolved"]
    unresolved_baseline = [
        name for name in unresolved if draw.factors[name].timing == "baseline"
    ]
    any_unresolved = bool(unresolved)
    any_baseline = bool(unresolved_baseline)
    fell_back = False
    if policy == "full_pretreatment_fallback" and any_baseline:
        chosen = pretreatment_names(draw)
        fell_back = True
    elif policy == "retain_unresolved":
        chosen = ["age", "sex", *included, *unresolved_baseline]
    else:
        chosen = ["age", "sex", *included]
    ordered = list(dict.fromkeys(chosen))
    if not ordered:
        ordered = ["age", "sex"]
    incomplete = policy == "reliability_aware" and any_unresolved
    validated = not incomplete
    meta = {
        "policy": policy,
        "incomplete": incomplete,
        "validated_causal_estimate": validated,
        "fell_back_to_full_pretreatment": fell_back,
        "n_unresolved": len(unresolved),
        "n_unresolved_baseline": len(unresolved_baseline),
        "n_clinical": len(clinical),
        "unresolved_rate": len(unresolved) / len(clinical) if clinical else 0.0,
        "unresolved_ids": unresolved,
    }
    return ordered, meta
