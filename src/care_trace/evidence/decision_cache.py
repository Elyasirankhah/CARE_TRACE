"""Disk cache for role decisions.

The key covers the structure, the evidence mode, and the prompt text.
Sample size and simulation seed are not part of the key, so those loops
do not repeat the same generation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from care_trace.evidence.roles import RoleDecision


def cache_key(structure: str, split: str, mode: str, payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{split}_{structure}_{mode}_{digest[:16]}"


def load_decisions(path: Path) -> list[RoleDecision] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        RoleDecision(
            variable=item["variable"],
            role=item["role"],
            timing=item["timing"],
            passage_ids=tuple(item["passage_ids"]),
            reasoning=item["reasoning"],
            adjustment=item["adjustment"],
            citation_ok=bool(item["citation_ok"]),
            backend=item["backend"],
            rejection=item.get("rejection", ""),
            model_adjustment=item.get("model_adjustment", ""),
            raw_text=item.get("raw_text", ""),
        )
        for item in raw
    ]


def store_decisions(path: Path, decisions: list[RoleDecision]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "variable": decision.variable,
            "role": decision.role,
            "timing": decision.timing,
            "passage_ids": list(decision.passage_ids),
            "reasoning": decision.reasoning,
            "adjustment": decision.adjustment,
            "citation_ok": decision.citation_ok,
            "backend": decision.backend,
            "rejection": decision.rejection,
            "model_adjustment": decision.model_adjustment,
            "raw_text": decision.raw_text,
        }
        for decision in decisions
    ]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
