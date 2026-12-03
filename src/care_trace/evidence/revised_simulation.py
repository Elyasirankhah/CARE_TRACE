"""Simulate the untouched held-out graphs.

Coefficients were declared for the structural contrast. They were not chosen
by looking up the Milestone 4 treatment-effect table. ``arrival_leak`` adds a
post-treatment near-copy of treatment to ``arrival_clock``. It is a leakage
variant, not a third independent world. The finite-sample total effect is 1
on every graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from care_trace.evidence.revised_cases import heldout_cases

TARGET_ATE = 1.0
GRAPHS = ("arrival_clock", "face_sheet_clock", "arrival_leak")
INDEPENDENT_GRAPHS = ("arrival_clock", "face_sheet_clock")


@dataclass(frozen=True)
class SimulatedFactor:
    name: str
    role: str
    timing: str


@dataclass
class RevisedDraw:
    graph: str
    n: int
    seed: int
    columns: dict[str, np.ndarray]
    treatment: np.ndarray
    outcome: np.ndarray
    ate: float
    factors: dict[str, SimulatedFactor]


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))


def _heldout(*numbers: int):
    by_id = {case.case_id: case for case in heldout_cases()}
    return [by_id[f"h{number:02d}"] for number in numbers]


def draw_graph(graph: str, n: int, seed: int) -> RevisedDraw:
    if graph not in GRAPHS:
        raise ValueError(f"unknown graph {graph}")
    if n < 50:
        raise ValueError("n must be at least 50")
    rng = np.random.default_rng(seed + {"arrival_clock": 0, "face_sheet_clock": 100_000, "arrival_leak": 200_000}[graph])
    if graph == "face_sheet_clock":
        return _face_sheet(rng, n, seed)
    return _arrival(rng, n, seed, leak=graph == "arrival_leak")


def _demographics(rng, n: int) -> tuple[dict[str, np.ndarray], dict[str, SimulatedFactor]]:
    columns = {
        "age": rng.normal(size=n),
        "sex": rng.binomial(1, 0.48, size=n).astype(float),
    }
    factors = {
        "age": SimulatedFactor("age", "irrelevant", "baseline"),
        "sex": SimulatedFactor("sex", "irrelevant", "baseline"),
    }
    return columns, factors


def _structural_ate(direct: float, mediator_load: float, mediator_outcome: float) -> float:
    total = direct + mediator_outcome * mediator_load
    if abs(total - TARGET_ATE) > 1e-12:
        raise RuntimeError("structural total effect is not 1")
    return total


def _arrival(rng, n: int, seed: int, leak: bool) -> RevisedDraw:
    cases = _heldout(1, 2, 3, 4, 5, 6)
    columns, factors = _demographics(rng, n)
    confounder = rng.normal(size=n)
    predictor = rng.normal(size=n)
    instrument = rng.normal(size=n)
    collider = 1.1 * confounder + 1.1 * predictor + rng.normal(scale=0.15, size=n)
    irrelevant = rng.normal(size=n)
    mediator_noise = rng.normal(scale=0.30, size=n)
    outcome_noise = rng.normal(scale=0.45, size=n)
    direct = 0.55
    mediator_load = 0.75
    mediator_outcome = 0.60
    _structural_ate(direct, mediator_load, mediator_outcome)
    treatment = rng.binomial(1, _sigmoid(-0.10 + 1.15 * confounder + 2.30 * instrument)).astype(int)

    def potential(treated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mediator = mediator_load * treated + mediator_noise
        outcome = (
            direct * treated
            + mediator_outcome * mediator
            + 1.45 * confounder
            + 1.70 * predictor
            + outcome_noise
        )
        return mediator, outcome

    _, outcome_1 = potential(np.ones(n))
    _, outcome_0 = potential(np.zeros(n))
    ate = float(np.mean(outcome_1 - outcome_0))
    mediator, outcome = potential(treatment.astype(float))
    values = {
        "h01": confounder,
        "h02": predictor,
        "h03": instrument,
        "h04": collider,
        "h05": mediator,
        "h06": irrelevant,
    }
    for case in cases:
        columns[case.case_id] = values[case.case_id]
        factors[case.case_id] = SimulatedFactor(case.case_id, case.true_role, case.known_timing)
    if leak:
        columns["post_decision_echo"] = 2.60 * treatment + rng.normal(scale=0.08, size=n)
        factors["post_decision_echo"] = SimulatedFactor("post_decision_echo", "post_treatment_copy", "post_treatment")
    return RevisedDraw("arrival_leak" if leak else "arrival_clock", n, seed, columns, treatment, outcome, ate, factors)


def _face_sheet(rng, n: int, seed: int) -> RevisedDraw:
    cases = _heldout(7, 8, 9, 10)
    columns, factors = _demographics(rng, n)
    confounder = rng.normal(size=n)
    predictor = rng.normal(size=n)
    instrument = rng.normal(size=n)
    collider = 1.1 * confounder + 1.1 * predictor + rng.normal(scale=0.15, size=n)
    outcome_noise = rng.normal(scale=0.45, size=n)
    treatment = rng.binomial(1, _sigmoid(-0.10 + 1.15 * confounder + 2.30 * instrument)).astype(int)
    outcome_1 = TARGET_ATE * np.ones(n) + 1.45 * confounder + 1.70 * predictor + outcome_noise
    outcome_0 = 1.45 * confounder + 1.70 * predictor + outcome_noise
    ate = float(np.mean(outcome_1 - outcome_0))
    outcome = np.where(treatment == 1, outcome_1, outcome_0)
    values = {"h07": confounder, "h08": predictor, "h09": instrument, "h10": collider}
    for case in cases:
        columns[case.case_id] = values[case.case_id]
        factors[case.case_id] = SimulatedFactor(case.case_id, case.true_role, case.known_timing)
    return RevisedDraw("face_sheet_clock", n, seed, columns, treatment, outcome, ate, factors)


def names_for(draw: RevisedDraw, group: str) -> list[str]:
    if group == "demographics":
        return ["age", "sex"]
    if group == "full_pretreatment":
        return [name for name, factor in draw.factors.items() if factor.timing == "baseline"]
    if group == "oracle_minimal":
        return [
            name
            for name, factor in draw.factors.items()
            if factor.timing == "baseline" and factor.role == "confounder"
        ]
    if group == "oracle_efficient":
        return [
            name
            for name, factor in draw.factors.items()
            if factor.timing == "baseline" and factor.role in {"confounder", "outcome_predictor"}
        ]
    raise ValueError(group)
