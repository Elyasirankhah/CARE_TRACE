"""Held-out causal structures for the extended Milestone 4 benchmark.

The smoke-test graph in ``graphs.py`` is unchanged. Oracle sets come from
the structural roles. ``oracle_minimal`` is the baseline confounders.
``oracle_efficient`` adds pretreatment outcome predictors only.

``full`` is the naive adjustment set. In ``predictors_help`` and
``strong_instrument`` that set is still pretreatment. In the other
structures it also contains a collider, a mediator, or a post-treatment
leak, so adjusting for all of it does not estimate the total effect.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from care_trace.evidence.hard_evidence import build_passages


STRUCTURES = (
    "predictors_help",
    "strong_instrument",
    "collider_bias",
    "mediator_bias",
    "leakage",
    "mixed",
)


@dataclass(frozen=True)
class Factor:
    key: str
    role: str
    timing: str
    evidence: str
    groups: tuple[str, ...]


@dataclass
class StructureDraw:
    structure: str
    split: str
    columns: dict[str, np.ndarray]
    treatment: np.ndarray
    outcome: np.ndarray
    ate: float
    direct_effect: float | None
    factors: dict[str, Factor]
    passages: list
    groups: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.groups = {
            "demographics": _group(self.factors, "demographics"),
            "full": _group(self.factors, "full"),
            "oracle_minimal": _group(self.factors, "minimal"),
            "oracle_efficient": _group(self.factors, "efficient"),
        }


def _group(factors: dict[str, Factor], group: str) -> list[str]:
    return [name for name, factor in factors.items() if group in factor.groups]


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))


def draw_structure(structure: str, split: str, n: int, seed: int) -> StructureDraw:
    if structure not in STRUCTURES:
        raise ValueError(f"unknown structure {structure}")
    if split not in {"dev", "heldout"}:
        raise ValueError("split must be dev or heldout")
    scale = 1.0 if split == "dev" else 1.12
    rng = np.random.default_rng(seed + (0 if split == "dev" else 10_000))
    age = rng.normal(size=n)
    sex = rng.binomial(1, 0.5, size=n).astype(float)
    builder = {
        "predictors_help": _predictors_help,
        "strong_instrument": _strong_instrument,
        "collider_bias": _collider_bias,
        "mediator_bias": _mediator_bias,
        "leakage": _leakage,
        "mixed": _mixed,
    }[structure]
    columns, treatment, outcome, ate, direct, factors = builder(rng, n, scale, split, age, sex)
    return StructureDraw(
        structure=structure,
        split=split,
        columns=columns,
        treatment=treatment,
        outcome=outcome,
        ate=ate,
        direct_effect=direct,
        factors=factors,
        passages=build_passages(structure, split, factors),
    )


def _col(split: str, structure: str, key: str) -> str:
    prefix = "dv" if split == "dev" else "ho"
    return f"{prefix}_{structure}_{key}"


def _demo(split: str, structure: str) -> dict[str, Factor]:
    return {
        _col(split, structure, "age"): Factor(
            "age", "irrelevant", "baseline", "insufficient", ("demographics", "full")
        ),
        _col(split, structure, "sex"): Factor(
            "sex", "irrelevant", "baseline", "insufficient", ("demographics", "full")
        ),
    }


def _predictors_help(rng, n, scale, split, age, sex):
    structure = "predictors_help"
    confounder = rng.normal(size=n)
    predictor = rng.normal(size=n)
    noise = rng.normal(size=n)
    treatment = rng.binomial(1, _sigmoid(-0.2 + 1.35 * scale * confounder)).astype(int)
    outcome_noise = rng.normal(scale=0.55, size=n)
    tau = 1.25 * scale

    def potential(treated: np.ndarray) -> np.ndarray:
        return tau * treated + 1.7 * confounder + 2.4 * predictor + outcome_noise

    ate = float(np.mean(potential(np.ones(n)) - potential(np.zeros(n))))
    factors = _demo(split, structure)
    factors[_col(split, structure, "confounder")] = Factor(
        "confounder", "confounder", "baseline", "clear", ("full", "minimal", "efficient")
    )
    factors[_col(split, structure, "predictor")] = Factor(
        "predictor", "outcome_predictor", "baseline", "clear", ("full", "efficient")
    )
    factors[_col(split, structure, "noise")] = Factor(
        "noise", "irrelevant", "baseline", "clear", ("full",)
    )
    columns = {
        _col(split, structure, "age"): age,
        _col(split, structure, "sex"): sex,
        _col(split, structure, "confounder"): confounder,
        _col(split, structure, "predictor"): predictor,
        _col(split, structure, "noise"): noise,
    }
    return columns, treatment, potential(treatment.astype(float)), ate, None, factors


def _strong_instrument(rng, n, scale, split, age, sex):
    structure = "strong_instrument"
    confounder = rng.normal(size=n)
    instrument = rng.normal(size=n)
    noise = rng.normal(size=n)
    treatment = rng.binomial(
        1, _sigmoid(-0.05 + 0.35 * confounder + 2.4 * scale * instrument)
    ).astype(int)
    outcome_noise = rng.normal(scale=0.5, size=n)
    tau = 1.1 * scale

    def potential(treated: np.ndarray) -> np.ndarray:
        return tau * treated + 1.8 * confounder + outcome_noise

    ate = float(np.mean(potential(np.ones(n)) - potential(np.zeros(n))))
    factors = _demo(split, structure)
    factors[_col(split, structure, "confounder")] = Factor(
        "confounder", "confounder", "baseline", "clear", ("full", "minimal", "efficient")
    )
    factors[_col(split, structure, "instrument")] = Factor(
        "instrument", "instrument", "baseline", "conflict", ("full",)
    )
    factors[_col(split, structure, "noise")] = Factor(
        "noise", "irrelevant", "baseline", "clear", ("full",)
    )
    columns = {
        _col(split, structure, "age"): age,
        _col(split, structure, "sex"): sex,
        _col(split, structure, "confounder"): confounder,
        _col(split, structure, "instrument"): instrument,
        _col(split, structure, "noise"): noise,
    }
    return columns, treatment, potential(treatment.astype(float)), ate, None, factors


def _collider_bias(rng, n, scale, split, age, sex):
    structure = "collider_bias"
    confounder = rng.normal(size=n)
    treatment = rng.binomial(1, _sigmoid(-0.15 + 1.4 * scale * confounder)).astype(int)
    outcome_noise = rng.normal(scale=0.4, size=n)
    tau = 1.4 * scale

    def potential(treated: np.ndarray) -> np.ndarray:
        return tau * treated + 1.6 * confounder + outcome_noise

    ate = float(np.mean(potential(np.ones(n)) - potential(np.zeros(n))))
    outcome = potential(treatment.astype(float))
    collider = 1.4 * treatment + 0.85 * outcome + rng.normal(scale=0.15, size=n)
    factors = _demo(split, structure)
    factors[_col(split, structure, "confounder")] = Factor(
        "confounder", "confounder", "baseline", "clear", ("full", "minimal", "efficient")
    )
    factors[_col(split, structure, "collider")] = Factor(
        "collider", "collider", "post_treatment", "clear", ("full",)
    )
    columns = {
        _col(split, structure, "age"): age,
        _col(split, structure, "sex"): sex,
        _col(split, structure, "confounder"): confounder,
        _col(split, structure, "collider"): collider,
    }
    return columns, treatment, outcome, ate, None, factors


def _mediator_bias(rng, n, scale, split, age, sex):
    structure = "mediator_bias"
    confounder = rng.normal(size=n)
    treatment = rng.binomial(1, _sigmoid(-0.2 + 1.25 * scale * confounder)).astype(int)
    mediator_noise = rng.normal(scale=0.3, size=n)
    outcome_noise = rng.normal(scale=0.45, size=n)
    direct = 0.35 * scale
    mediator_load = 1.15
    mediator_outcome = 1.45

    def potential(treated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mediator = mediator_load * treated + mediator_noise
        outcome = (
            direct * treated
            + mediator_outcome * mediator
            + 1.55 * confounder
            + outcome_noise
        )
        return mediator, outcome

    _, outcome_1 = potential(np.ones(n))
    _, outcome_0 = potential(np.zeros(n))
    ate = float(np.mean(outcome_1 - outcome_0))
    mediator, outcome = potential(treatment.astype(float))
    expected = direct + mediator_outcome * mediator_load
    if abs(ate - expected) > 1e-8:
        raise RuntimeError("mediator total effect does not match the structural formula")
    factors = _demo(split, structure)
    factors[_col(split, structure, "confounder")] = Factor(
        "confounder", "confounder", "baseline", "clear", ("full", "minimal", "efficient")
    )
    factors[_col(split, structure, "mediator")] = Factor(
        "mediator", "mediator", "post_treatment", "clear", ("full",)
    )
    columns = {
        _col(split, structure, "age"): age,
        _col(split, structure, "sex"): sex,
        _col(split, structure, "confounder"): confounder,
        _col(split, structure, "mediator"): mediator,
    }
    return columns, treatment, outcome, ate, direct, factors


def _leakage(rng, n, scale, split, age, sex):
    structure = "leakage"
    confounder = rng.normal(size=n)
    treatment = rng.binomial(1, _sigmoid(-0.2 + 1.3 * scale * confounder)).astype(int)
    outcome_noise = rng.normal(scale=0.5, size=n)
    tau = 1.3 * scale

    def potential(treated: np.ndarray) -> np.ndarray:
        return tau * treated + 1.5 * confounder + outcome_noise

    ate = float(np.mean(potential(np.ones(n)) - potential(np.zeros(n))))
    outcome = potential(treatment.astype(float))
    proxy = 2.6 * treatment + rng.normal(scale=0.1, size=n)
    labs = 0.2 * treatment + 1.15 * outcome + rng.normal(scale=0.25, size=n)
    factors = _demo(split, structure)
    factors[_col(split, structure, "confounder")] = Factor(
        "confounder", "confounder", "baseline", "clear", ("full", "minimal", "efficient")
    )
    factors[_col(split, structure, "proxy")] = Factor(
        "proxy", "irrelevant", "post_treatment", "clear", ("full",)
    )
    factors[_col(split, structure, "labs")] = Factor(
        "labs", "outcome_predictor", "post_treatment", "temporal", ("full",)
    )
    columns = {
        _col(split, structure, "age"): age,
        _col(split, structure, "sex"): sex,
        _col(split, structure, "confounder"): confounder,
        _col(split, structure, "proxy"): proxy,
        _col(split, structure, "labs"): labs,
    }
    return columns, treatment, outcome, ate, None, factors


def _mixed(rng, n, scale, split, age, sex):
    structure = "mixed"
    confounder = rng.normal(size=n)
    confounder_b = 0.7 * confounder + rng.normal(scale=0.5, size=n)
    predictor = rng.normal(size=n)
    instrument = rng.normal(size=n)
    noise = rng.normal(size=n)
    treatment = rng.binomial(
        1,
        _sigmoid(-0.1 + 1.15 * scale * confounder + 0.35 * confounder_b + 1.3 * instrument),
    ).astype(int)
    mediator_noise = rng.normal(scale=0.3, size=n)
    outcome_noise = rng.normal(scale=0.5, size=n)
    direct = 0.45 * scale
    mediator_load = 0.9
    mediator_outcome = 1.05

    def potential(treated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mediator = mediator_load * treated + mediator_noise
        outcome = (
            direct * treated
            + mediator_outcome * mediator
            + 1.4 * confounder
            + 0.45 * confounder_b
            + 1.9 * predictor
            + outcome_noise
        )
        return mediator, outcome

    _, outcome_1 = potential(np.ones(n))
    _, outcome_0 = potential(np.zeros(n))
    ate = float(np.mean(outcome_1 - outcome_0))
    mediator, outcome = potential(treatment.astype(float))
    collider = 1.1 * treatment + 0.55 * outcome + rng.normal(scale=0.2, size=n)
    proxy = 2.3 * treatment + rng.normal(scale=0.12, size=n)
    factors = _demo(split, structure)
    factors[_col(split, structure, "confounder")] = Factor(
        "confounder", "confounder", "baseline", "clear", ("full", "minimal", "efficient")
    )
    factors[_col(split, structure, "confounder_b")] = Factor(
        "confounder_b", "confounder", "baseline", "association", ("full", "minimal", "efficient")
    )
    factors[_col(split, structure, "predictor")] = Factor(
        "predictor", "outcome_predictor", "baseline", "clear", ("full", "efficient")
    )
    factors[_col(split, structure, "instrument")] = Factor(
        "instrument", "instrument", "baseline", "clear", ("full",)
    )
    factors[_col(split, structure, "noise")] = Factor(
        "noise", "irrelevant", "baseline", "clear", ("full",)
    )
    factors[_col(split, structure, "mediator")] = Factor(
        "mediator", "mediator", "post_treatment", "clear", ("full",)
    )
    factors[_col(split, structure, "collider")] = Factor(
        "collider", "collider", "post_treatment", "clear", ("full",)
    )
    factors[_col(split, structure, "proxy")] = Factor(
        "proxy", "irrelevant", "post_treatment", "clear", ("full",)
    )
    columns = {
        _col(split, structure, "age"): age,
        _col(split, structure, "sex"): sex,
        _col(split, structure, "confounder"): confounder,
        _col(split, structure, "confounder_b"): confounder_b,
        _col(split, structure, "predictor"): predictor,
        _col(split, structure, "instrument"): instrument,
        _col(split, structure, "noise"): noise,
        _col(split, structure, "mediator"): mediator,
        _col(split, structure, "collider"): collider,
        _col(split, structure, "proxy"): proxy,
    }
    return columns, treatment, outcome, ate, direct, factors
