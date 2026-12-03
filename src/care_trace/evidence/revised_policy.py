"""Separate raw role labels from citation checks and from the timing gate.

A failed citation keeps the generated role. Known post-treatment timing
cannot be overridden by the model. No-retrieval decisions do not need a
citation. Retrieval-grounded decisions that are not abstentions do.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from care_trace.evidence.revised_cases import VariableCase
from care_trace.evidence.roles import ADJUSTMENTS, ROLES, TIMINGS

# Frozen before the held-out treatment-effect run. Failed cases stay in the
# denominator. A later prompt edit is not part of this policy.
FROZEN_FAILURE_POLICY = {
    "invalid_json": "no role credit; final adjustment is abstain; the case remains",
    "truncated_output": "primary evaluation counts it as a failure",
    "unsupported_or_empty_retrieval_citation": "generated role is kept; final adjustment is do_not_adjust",
    "abstention": "final adjustment is abstain; the case remains",
    "verified_post_treatment_timing": "the chart clock overrides the model",
    "no_retrieval_empty_citation": "legal; the role rules still apply",
    "drop_failed_cases": False,
}


_SHARED_RULES = (
    "You label one candidate variable for a causal analysis of early rehabilitation "
    "and 30-day readmission or death. "
    "An association is not enough to call a variable a common cause. "
    "Allowed roles: confounder, outcome_predictor, instrument, mediator, collider, irrelevant, unknown. "
    "Allowed timing guesses: baseline, post_treatment, unknown. "
    "Allowed adjustment: adjust, do_not_adjust, abstain. "
    "Use adjust only for a baseline common cause of treatment and outcome, "
    "or for a baseline variable that predicts the outcome and does not affect treatment. "
    "Do not adjust an instrument, a mediator, a collider, an irrelevant variable, "
    "or anything recorded after treatment. "
    "Abstain when the available information does not support a role. "
    "Return one JSON object with keys role, timing, passage_ids, reasoning, adjustment."
)


def no_retrieval_prompt(case: VariableCase) -> str:
    return (
        f"{_SHARED_RULES} "
        "No passage was supplied. Reason from the research question, the variable description, "
        "the chart clock, and your general knowledge. "
        "Do not invent passage ids. An empty passage_ids list is the correct citation field. "
        "You may abstain.\n"
        f"Variable id: {case.case_id}\n"
        f"Name: {case.display_name}\n"
        f"Description: {case.description}\n"
        f"Chart clock: {case.clock_phrase()}.\n"
        "No passage was supplied."
    )


def retrieval_prompt(case: VariableCase, passages: list) -> str:
    blocks = []
    for passage in passages:
        blocks.append(f"PASSAGE {passage.passage_id}\n{passage.text}")
    joined = "\n\n".join(blocks) if blocks else "No passage was retrieved."
    return (
        f"{_SHARED_RULES} "
        "Use only the passages below. A non-abstaining decision must cite a supplied passage id "
        "that supports the claim. An empty passage_ids list means you abstain. "
        "Do not cite a passage that was not shown.\n"
        f"Variable id: {case.case_id}\n"
        f"Name: {case.display_name}\n"
        f"Description: {case.description}\n"
        f"Chart clock: {case.clock_phrase()}.\n\n"
        f"{joined}"
    )


@dataclass(frozen=True)
class ParsedCompletion:
    raw_text: str
    json_valid: bool
    generated_role: str | None
    generated_timing: str | None
    generated_adjustment: str | None
    generated_citations: tuple[str, ...]
    generated_reasoning: str
    truncated: bool
    rejection: str


def _last_json_object(text: str) -> dict | None:
    """Use the last JSON object so a think block cannot hide the answer."""
    decoder = json.JSONDecoder()
    found = None
    start = 0
    while True:
        brace = text.find("{", start)
        if brace < 0:
            return found
        try:
            payload, offset = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            start = brace + 1
            continue
        if isinstance(payload, dict):
            found = payload
        start = max(offset, brace + 1)


def parse_completion(text: str, truncated: bool) -> ParsedCompletion:
    payload = _last_json_object(text)
    if payload is None:
        reason = "output truncation" if truncated or "{" in text else "invalid JSON"
        return ParsedCompletion(text, False, None, None, None, (), "", truncated, reason)
    if not isinstance(payload, dict):
        return ParsedCompletion(text, False, None, None, None, (), "", truncated, "invalid JSON")
    role = payload.get("role")
    timing = payload.get("timing")
    adjustment = payload.get("adjustment")
    cited = payload.get("passage_ids")
    reasoning = payload.get("reasoning")
    if role not in ROLES or timing not in TIMINGS or adjustment not in ADJUSTMENTS:
        return ParsedCompletion(text, False, None, None, None, (), "", truncated, "missing required field")
    if not isinstance(cited, list) or not all(isinstance(item, str) for item in cited):
        return ParsedCompletion(
            text, False, role, timing, adjustment, (), str(reasoning or ""), truncated, "invalid citation format"
        )
    if not isinstance(reasoning, str):
        reasoning = ""
    return ParsedCompletion(
        text, True, role, timing, adjustment, tuple(cited), reasoning.strip(), truncated, ""
    )


def citation_status(parsed: ParsedCompletion, supplied_ids: set[str], supporting_ids: set[str]) -> str:
    if not parsed.json_valid:
        return "unavailable"
    if not parsed.generated_citations:
        return "empty"
    if any(item not in supplied_ids for item in parsed.generated_citations):
        return "invalid_id"
    if any(item in supporting_ids for item in parsed.generated_citations):
        return "supported"
    return "retrieved_but_not_supporting"


@dataclass(frozen=True)
class DecisionRecord:
    case_id: str
    arm: str
    known_timing: str
    true_role: str
    raw_text: str
    json_valid: bool
    generated_role: str | None
    generated_timing: str | None
    generated_adjustment: str | None
    generated_citations: tuple[str, ...]
    citation_status: str
    citation_valid: bool
    truncated: bool
    rejection: str
    final_adjustment: str


def finalize(case: VariableCase, arm: str, parsed: ParsedCompletion, supplied_ids: set[str]) -> DecisionRecord:
    status = citation_status(parsed, supplied_ids, case.supporting_ids())
    citation_valid = status in {"empty", "supported", "retrieved_but_not_supporting"}
    rejection = parsed.rejection
    final = "abstain"
    abstaining = (
        not parsed.json_valid
        or parsed.generated_role in {None, "unknown"}
        or parsed.generated_adjustment == "abstain"
    )
    if abstaining:
        final = "abstain"
        if not parsed.json_valid:
            rejection = rejection or "invalid JSON"
    elif arm == "no_retrieval":
        final, rejection = _apply_rules(case, parsed, rejection, require_support=False, status=status)
    else:
        if status == "empty":
            final = "do_not_adjust"
            rejection = rejection or "empty citation on a retrieval arm"
        elif status == "invalid_id":
            final = "do_not_adjust"
            rejection = rejection or "incorrect citation identifiers"
            citation_valid = False
        elif status != "supported":
            final = "do_not_adjust"
            rejection = rejection or "citation does not support this variable"
        else:
            final, rejection = _apply_rules(case, parsed, rejection, require_support=True, status=status)
    return DecisionRecord(
        case_id=case.case_id,
        arm=arm,
        known_timing=case.known_timing,
        true_role=case.true_role,
        raw_text=parsed.raw_text,
        json_valid=parsed.json_valid,
        generated_role=parsed.generated_role,
        generated_timing=parsed.generated_timing,
        generated_adjustment=parsed.generated_adjustment,
        generated_citations=parsed.generated_citations,
        citation_status=status,
        citation_valid=citation_valid,
        truncated=parsed.truncated,
        rejection=rejection,
        final_adjustment=final,
    )


def _apply_rules(case, parsed, rejection, require_support: bool, status: str) -> tuple[str, str]:
    if case.known_timing != "baseline":
        return "do_not_adjust", rejection or "verified timing is not baseline"
    if parsed.generated_adjustment != "adjust":
        return "do_not_adjust", rejection
    if parsed.generated_role not in {"confounder", "outcome_predictor"}:
        return "do_not_adjust", rejection or "adjustment rule"
    if require_support and status != "supported":
        return "do_not_adjust", rejection or "citation does not support this variable"
    return "adjust", rejection


def record_to_dict(record: DecisionRecord) -> dict:
    return {
        "case_id": record.case_id,
        "arm": record.arm,
        "known_timing": record.known_timing,
        "true_role": record.true_role,
        "raw_text": record.raw_text,
        "json_valid": record.json_valid,
        "generated_role": record.generated_role,
        "generated_timing": record.generated_timing,
        "generated_adjustment": record.generated_adjustment,
        "generated_citations": list(record.generated_citations),
        "citation_status": record.citation_status,
        "citation_valid": record.citation_valid,
        "truncated": record.truncated,
        "rejection": record.rejection,
        "final_adjustment": record.final_adjustment,
    }
