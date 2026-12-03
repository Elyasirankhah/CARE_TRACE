"""Scores for the revised diagnostic. Role scores use the generated role.

Final-adjustment scores use the policy after citation and timing checks.
Invalid JSON counts as an incorrect role and is left out of macro-F1.
"""

from __future__ import annotations

import numpy as np

from care_trace.evidence.retrieve import mean_reciprocal_rank, recall_at_k
from care_trace.evidence.revised_cases import VariableCase, should_adjust
from care_trace.evidence.revised_policy import DecisionRecord
from care_trace.evidence.roles import ROLES


def retrieval_summary(ranked_by_case: dict[str, list[str]], cases: tuple[VariableCase, ...]) -> dict:
    recall1 = []
    recall3 = []
    mrr = []
    for case in cases:
        ranked = ranked_by_case[case.case_id]
        relevant = case.supporting_ids()
        recall1.append(recall_at_k(ranked, relevant, 1))
        recall3.append(recall_at_k(ranked, relevant, 3))
        mrr.append(mean_reciprocal_rank(ranked, relevant))
    return {
        "recall_at_1": float(np.mean(recall1)),
        "recall_at_3": float(np.mean(recall3)),
        "mrr": float(np.mean(mrr)),
        "n_queries": len(cases),
    }


def summarize_records(records: list[DecisionRecord], cases: tuple[VariableCase, ...]) -> dict:
    by_id = {case.case_id: case for case in cases}
    valid = [record for record in records if record.json_valid and record.generated_role is not None]
    role_hits = [
        record.generated_role == by_id[record.case_id].true_role
        for record in records
        if record.generated_role is not None
    ]
    role_accuracy = float(np.mean([
        record.generated_role == by_id[record.case_id].true_role
        for record in records
    ])) if records else float("nan")
    selected = {record.case_id for record in records if record.final_adjustment == "adjust"}
    truth = {case.case_id for case in cases if should_adjust(case)}
    tp = len(selected & truth)
    precision = tp / len(selected) if selected else 0.0
    recall = tp / len(truth) if truth else float("nan")
    model_abstained = [
        (not record.json_valid)
        or record.generated_role in {None, "unknown"}
        or record.generated_adjustment == "abstain"
        for record in records
    ]
    return {
        "n": len(records),
        "json_validity": float(np.mean([record.json_valid for record in records])) if records else float("nan"),
        "truncation_rate": float(np.mean([record.truncated for record in records])) if records else float("nan"),
        "citation_valid_rate": float(np.mean([record.citation_valid for record in records])) if records else float("nan"),
        "citation_supported_rate": float(np.mean([record.citation_status == "supported" for record in records])) if records else float("nan"),
        "empty_citation_rate": float(np.mean([record.citation_status == "empty" for record in records])) if records else float("nan"),
        "raw_role_accuracy": role_accuracy,
        "raw_role_accuracy_among_parsed": float(np.mean(role_hits)) if role_hits else float("nan"),
        "raw_role_macro_f1": _macro_f1(
            [by_id[record.case_id].true_role for record in valid],
            [record.generated_role for record in valid],
        ),
        "adjustment_precision": precision,
        "adjustment_recall": recall,
        "model_abstention_rate": float(np.mean(model_abstained)) if records else float("nan"),
        "final_abstention_rate": float(np.mean([record.final_adjustment == "abstain" for record in records])) if records else float("nan"),
    }


def _field(record, name: str):
    if isinstance(record, dict):
        return record[name]
    return getattr(record, name)


def primary_role_table(records: list, cases: tuple[VariableCase, ...]) -> dict:
    """Score every case. Invalid JSON and truncated text are failures.

    ``summarize_records`` leaves invalid JSON out of macro-F1. That archived
    number is kept here as ``archived_macro_f1`` so the two denominators stay
    visible. The primary accuracy and primary macro-F1 use all ``n`` cases.
    """
    by_id = {case.case_id: case for case in cases}
    y_true = []
    y_primary = []
    y_archived_true = []
    y_archived_pred = []
    for record in records:
        truth = by_id[_field(record, "case_id")].true_role
        role = _field(record, "generated_role")
        valid = bool(_field(record, "json_valid")) and role is not None
        truncated = bool(_field(record, "truncated"))
        y_true.append(truth)
        y_primary.append(role if valid and not truncated else None)
        if valid:
            y_archived_true.append(truth)
            y_archived_pred.append(role)
    compared = [pred == truth for pred, truth in zip(y_primary, y_true)]
    return {
        "n": len(records),
        "n_primary": len(records),
        "n_archived_macro_f1": len(y_archived_true),
        "json_invalid": int(sum(not bool(_field(record, "json_valid")) for record in records)),
        "truncated": int(sum(bool(_field(record, "truncated")) for record in records)),
        "primary_role_accuracy": float(np.mean(compared)) if compared else float("nan"),
        "primary_macro_f1": _macro_f1(y_true, y_primary),
        "archived_macro_f1": _macro_f1(y_archived_true, y_archived_pred),
    }


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    scores = []
    for label in ROLES:
        tp = sum(truth == label and pred == label for truth, pred in zip(y_true, y_pred))
        fp = sum(truth != label and pred == label for truth, pred in zip(y_true, y_pred))
        fn = sum(truth == label and pred != label for truth, pred in zip(y_true, y_pred))
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores)) if scores else float("nan")
