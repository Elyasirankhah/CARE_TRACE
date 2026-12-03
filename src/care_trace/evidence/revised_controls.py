"""Evidence controls for the held-out language-model job.

These functions copy passage text into a new list. They do not edit the
frozen case records or the prompt wording. Support is still decided by the
frozen passage id, not by a new rule.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from care_trace.evidence.revised_cases import EvidencePassage, VariableCase

_IRRELEVANT = "A note about cargo insurance and harbor depth, with no clinical timing."
_CONFLICT = (
    "A later memo says this field is an office label and is not connected "
    "to the rehabilitation start or to a 30-day return."
)


def control_passages(cases: tuple[VariableCase, ...] | list[VariableCase], mode: str, seed: int = 0) -> dict[str, list]:
    if mode == "oracle":
        return {case.case_id: [passage for passage in case.passages if passage.supports] for case in cases}
    if mode == "irrelevant":
        return {case.case_id: [_retitle(case, _IRRELEVANT)] for case in cases}
    if mode == "insufficient":
        return {
            case.case_id: [[passage for passage in case.passages if not passage.supports][-1]]
            for case in cases
        }
    if mode == "conflicting":
        shown = {}
        for case in cases:
            support = [passage for passage in case.passages if passage.supports]
            conflict = EvidencePassage(f"conflict-{case.case_id}", _CONFLICT, False)
            shown[case.case_id] = support + [conflict]
        return shown
    if mode == "shuffled":
        return _permute_support(cases, seed)
    if mode == "incorrect":
        return _swap_roles(cases)
    raise ValueError(mode)


def _support(case: VariableCase) -> EvidencePassage:
    return next(passage for passage in case.passages if passage.supports)


def _retitle(case: VariableCase, text: str) -> EvidencePassage:
    return replace(_support(case), text=text)


def _permute_support(cases, seed: int) -> dict[str, list]:
    ordered = list(cases)
    texts = [_support(case).text for case in ordered]
    order = np.random.default_rng(seed).permutation(len(texts))
    shown = {}
    for case, index in zip(ordered, order):
        shown[case.case_id] = [_retitle(case, texts[int(index)])]
    return shown


def _swap_roles(cases) -> dict[str, list]:
    by_role: dict[str, list[VariableCase]] = {}
    for case in cases:
        by_role.setdefault(case.true_role, []).append(case)
    donor = {}
    pairs = (("confounder", "collider"), ("instrument", "mediator"), ("outcome_predictor", "irrelevant"))
    for left, right in pairs:
        donor.update(_pair(by_role.get(left, []), by_role.get(right, [])))
    shown = {}
    for case in cases:
        if case.case_id in donor:
            shown[case.case_id] = [_retitle(case, _support(donor[case.case_id]).text)]
        else:
            shown[case.case_id] = [_support(case)]
    return shown


def _pair(left: list[VariableCase], right: list[VariableCase]) -> dict[str, VariableCase]:
    if not left or not right:
        return {}
    mapping = {}
    for index, case in enumerate(left):
        mapping[case.case_id] = right[index % len(right)]
    for index, case in enumerate(right):
        mapping[case.case_id] = left[index % len(left)]
    return mapping
