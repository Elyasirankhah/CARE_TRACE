"""Causal-role decisions. An association is not treated as a causal role.

The development reader is a lexical stand-in for the CPU run. It is not
Qwen3-8B. The Qwen class loads only when that backend is requested, and it
refuses a GPU smaller than 20 GB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

ROLES = (
    "confounder",
    "outcome_predictor",
    "instrument",
    "mediator",
    "collider",
    "irrelevant",
    "unknown",
)
TIMINGS = ("baseline", "post_treatment", "unknown")
ADJUSTMENTS = ("adjust", "do_not_adjust", "abstain")

_MIN_QWEN_BYTES = 20 * 1024**3


@dataclass(frozen=True)
class RoleDecision:
    variable: str
    role: str
    timing: str
    passage_ids: tuple[str, ...]
    reasoning: str
    adjustment: str
    citation_ok: bool
    backend: str
    rejection: str = ""
    model_adjustment: str = ""
    raw_text: str = ""


def assert_qwen8b_device(device: str) -> None:
    if device != "cuda":
        raise RuntimeError(
            "Qwen3-8B is configured for one CUDA device. The laptop CPU run uses "
            "the development reader. Use one Yale B200 for this backend."
        )
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for Qwen3-8B")
    props = torch.cuda.get_device_properties(0)
    if props.total_memory < _MIN_QWEN_BYTES:
        gib = props.total_memory / 1024**3
        raise RuntimeError(
            f"{props.name} has {gib:.1f} GiB. Qwen3-8B bf16 needs a larger GPU. "
            "Submit scripts/yale_milestone4.sbatch on one B200."
        )


def validate_payload(payload: dict, retrieved_ids: set[str], variable: str) -> RoleDecision:
    role = payload.get("role")
    timing = payload.get("timing")
    adjustment = payload.get("adjustment")
    cited = payload.get("passage_ids")
    reasoning = payload.get("reasoning")
    if role not in ROLES or timing not in TIMINGS or adjustment not in ADJUSTMENTS:
        return _abstain(variable, "the response missed a required field", "qwen3-8b", False)
    if not isinstance(cited, list) or not all(isinstance(item, str) for item in cited):
        return RoleDecision(
            variable=variable,
            role=role,
            timing=timing,
            passage_ids=(),
            reasoning="passage ids were not a list of strings",
            adjustment="abstain",
            citation_ok=False,
            backend="qwen3-8b",
            rejection="invalid citation format",
            model_adjustment=adjustment,
        )
    if not isinstance(reasoning, str) or not reasoning.strip():
        return _abstain(variable, "reasoning was empty", "qwen3-8b", False)
    missing = [item for item in cited if item not in retrieved_ids]
    citation_ok = True
    rejection = ""
    if missing:
        citation_ok = False
        rejection = "incorrect citation identifiers"
    model_adjustment = adjustment
    if role == "unknown" and adjustment != "abstain":
        adjustment = "abstain"
        rejection = rejection or "unknown evidence must abstain"
    adjustable = role in {"confounder", "outcome_predictor"} and timing == "baseline"
    if adjustment == "adjust" and not adjustable:
        adjustment = "do_not_adjust"
        rejection = rejection or "adjustment rule"
    return RoleDecision(
        variable=variable,
        role=role,
        timing=timing,
        passage_ids=tuple(cited),
        reasoning=reasoning.strip(),
        adjustment=adjustment,
        citation_ok=citation_ok,
        backend="qwen3-8b",
        rejection=rejection,
        model_adjustment=model_adjustment,
    )


def _abstain(
    variable: str, reasoning: str, backend: str, citation_ok: bool, rejection: str = ""
) -> RoleDecision:
    return RoleDecision(
        variable=variable,
        role="unknown",
        timing="unknown",
        passage_ids=(),
        reasoning=reasoning,
        adjustment="abstain",
        citation_ok=citation_ok,
        backend=backend,
        rejection=rejection,
    )


_RULES = (
    (
        "does not state when it was measured",
        "unknown",
        "unknown",
        "abstain",
    ),
    (
        "both the treatment and the outcome change this measure",
        "collider",
        "post_treatment",
        "do_not_adjust",
    ),
    (
        "rehabilitation changes this measure",
        "mediator",
        "post_treatment",
        "do_not_adjust",
    ),
    (
        "strongly tracks whether early rehabilitation was given",
        "irrelevant",
        "post_treatment",
        "do_not_adjust",
    ),
    (
        "tracks the later outcome",
        "outcome_predictor",
        "post_treatment",
        "do_not_adjust",
    ),
    (
        "more likely to receive early rehabilitation and more likely to be readmitted",
        "confounder",
        "baseline",
        "adjust",
    ),
    (
        "does not link it to who receives rehabilitation",
        "outcome_predictor",
        "baseline",
        "do_not_adjust",
    ),
    (
        "changes who receives early rehabilitation",
        "instrument",
        "baseline",
        "do_not_adjust",
    ),
    (
        "states no link to early rehabilitation",
        "irrelevant",
        "baseline",
        "do_not_adjust",
    ),
)


class DevelopmentReader:
    """Map explicit synthetic cues to roles. This is not a language model."""

    backend = "development_reader"

    def decide(self, variable: str, hits: list, passages_by_id: dict) -> RoleDecision:
        retrieved_ids = {hit.passage_id for hit in hits}
        named = [
            passages_by_id[hit.passage_id].text
            for hit in hits
            if hit.passage_id in passages_by_id
            and f"Variable {variable}." in passages_by_id[hit.passage_id].text
        ]
        if not named:
            return _abstain(variable, "no retrieved passage names this variable", self.backend, True)
        blob = " ".join(named).lower()
        if "associated with" in blob and "more likely to receive" not in blob and "changes who receives" not in blob:
            return _abstain(
                variable,
                "the passage reports an association without a causal role",
                self.backend,
                True,
            )
        for phrase, role, timing, adjustment in _RULES:
            if phrase in blob:
                return RoleDecision(
                    variable=variable,
                    role=role,
                    timing=timing,
                    passage_ids=tuple(sorted(retrieved_ids)),
                    reasoning=f"The retrieved text matched a predeclared cue for {role}.",
                    adjustment=adjustment,
                    citation_ok=True,
                    backend=self.backend,
                )
        return _abstain(variable, "no cue matched", self.backend, True)


def build_prompt(variable: str, passages: list) -> str:
    blocks = []
    for passage in passages:
        blocks.append(
            f"PASSAGE {passage.passage_id} kind={passage.kind} source={passage.source_id}\n{passage.text}"
        )
    joined = "\n\n".join(blocks) if blocks else "No passage was retrieved."
    return (
        "You label one candidate variable for a causal analysis. "
        "An association is not enough to call a variable a confounder. "
        "Abstain when the passages do not state timing and a role. "
        "Cite only passage ids shown below. "
        "Return one JSON object with keys role, timing, passage_ids, reasoning, adjustment.\n"
        f"Variable: {variable}\n"
        "Allowed roles: confounder, outcome_predictor, instrument, mediator, collider, irrelevant, unknown.\n"
        "Allowed timing: baseline, post_treatment, unknown.\n"
        "Allowed adjustment: adjust, do_not_adjust, abstain.\n"
        "Use adjust for a baseline confounder or a baseline outcome predictor. "
        "Do not adjust an instrument, mediator, collider, irrelevant variable, "
        "or anything measured after treatment.\n\n"
        f"{joined}"
    )


def parse_model_json(text: str, variable: str, retrieved_ids: set[str]) -> RoleDecision:
    """Parse one model completion. Invalid JSON or bad citations abstain."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        decision = _abstain(
            variable,
            "the model did not return JSON",
            "qwen3-8b",
            False,
            "output truncation" if start >= 0 else "invalid JSON",
        )
    else:
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            decision = _abstain(
                variable, "the model JSON did not parse", "qwen3-8b", False, "invalid JSON"
            )
        else:
            decision = validate_payload(payload, retrieved_ids, variable)
    return RoleDecision(
        variable=decision.variable,
        role=decision.role,
        timing=decision.timing,
        passage_ids=decision.passage_ids,
        reasoning=decision.reasoning,
        adjustment=decision.adjustment,
        citation_ok=decision.citation_ok,
        backend="qwen3-8b",
        rejection=decision.rejection,
        model_adjustment=decision.model_adjustment,
        raw_text=text,
    )


class QwenRoleClassifier:
    def __init__(self, model_name: str = "Qwen/Qwen3-8B", device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = device
        self.backend = "qwen3-8b"
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        assert_qwen8b_device(self.device)
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        )

    def decide(self, variable: str, hits: list, passages_by_id: dict) -> RoleDecision:
        self._load()
        import torch

        retrieved = [passages_by_id[hit.passage_id] for hit in hits if hit.passage_id in passages_by_id]
        prompt = build_prompt(variable, retrieved)
        messages = [{"role": "user", "content": prompt}]
        chat = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens = self._tokenizer(chat, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            output = self._model.generate(**tokens, max_new_tokens=400, do_sample=False)
        text = self._tokenizer.decode(output[0][tokens["input_ids"].shape[1] :], skip_special_tokens=True)
        decision = parse_model_json(text, variable, {hit.passage_id for hit in hits})
        return RoleDecision(
            variable=decision.variable,
            role=decision.role,
            timing=decision.timing,
            passage_ids=decision.passage_ids,
            reasoning=decision.reasoning,
            adjustment=decision.adjustment,
            citation_ok=decision.citation_ok,
            backend=decision.backend,
            rejection=decision.rejection,
            model_adjustment=decision.model_adjustment,
            raw_text=text,
        )


def macro_f1(y_true: list[str], y_pred: list[str], labels: tuple[str, ...] = ROLES) -> dict:
    per_role = {}
    f1_values = []
    for label in labels:
        tp = sum(truth == label and pred == label for truth, pred in zip(y_true, y_pred))
        fp = sum(truth != label and pred == label for truth, pred in zip(y_true, y_pred))
        fn = sum(truth == label and pred != label for truth, pred in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = sum(truth == label for truth in y_true)
        per_role[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
        }
        if support:
            f1_values.append(f1)
    abstain_truth = [truth == "unknown" for truth in y_true]
    abstain_pred = [pred == "unknown" for pred in y_pred]
    abstain_tp = sum(truth and pred for truth, pred in zip(abstain_truth, abstain_pred))
    abstain_support = sum(abstain_truth)
    return {
        "macro_f1": float(np.mean(f1_values) if f1_values else 0.0),
        "per_role": per_role,
        "abstention_recall": float(abstain_tp / abstain_support) if abstain_support else float("nan"),
    }
