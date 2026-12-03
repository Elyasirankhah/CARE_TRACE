"""Six independent Milestone 6 equation families.

Coefficients were declared before any Milestone 6 fit. They were not taken
from the Milestone 5 treatment-effect table and they are not revised after
that fit. ``response_curve`` stores a non-constant conditional effect. That
vector is not a CATE estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from care_trace.evidence.milestone6_cases import cases_by_graph
from care_trace.evidence.revised_simulation import RevisedDraw, SimulatedFactor

TARGET_ATE = 1.0
FAMILIES = (
    "ward_panel",
    "bay_instrument",
    "index_collider",
    "transfer_path",
    "mixed_board",
    "response_curve",
)
OFFSETS = {
    "ward_panel": 0,
    "bay_instrument": 1_000_000,
    "index_collider": 2_000_000,
    "transfer_path": 3_000_000,
    "mixed_board": 4_000_000,
    "response_curve": 5_000_000,
}

# full_pretreatment_appropriate is a design label, not a result.
FROZEN_SPEC = {
    "ward_panel": {
        "full_pretreatment_appropriate": True,
        "reason": "Several confounders of different strength, a pretreatment predictor, and an irrelevant column. No instrument, collider, or post-treatment variable.",
        "probe_confounder": "v01",
        "probe_risky": "v05",
        "risky_kind": "irrelevant",
    },
    "bay_instrument": {
        "full_pretreatment_appropriate": False,
        "reason": "A strong instrument enters treatment only. Full pretreatment stays unbiased for AIPW and spends effective sample size.",
        "probe_confounder": "v06",
        "probe_risky": "v08",
        "risky_kind": "instrument",
    },
    "index_collider": {
        "full_pretreatment_appropriate": False,
        "reason": "The pretreatment collider's parents are unobserved, so they cannot be adjusted. Full pretreatment includes the collider.",
        "probe_confounder": "v10",
        "probe_risky": "v12",
        "risky_kind": "collider_unobserved_parents",
    },
    "transfer_path": {
        "full_pretreatment_appropriate": True,
        "reason": "The mediator and the order stamp are post-treatment. The pretreatment set has a confounder, a predictor, and an irrelevant column.",
        "probe_confounder": "v14",
        "probe_risky": "v16",
        "risky_kind": "post_treatment_mediator",
    },
    "mixed_board": {
        "full_pretreatment_appropriate": False,
        "reason": "Mixed baseline roles plus a mediator. The collider's parents are both pretreatment, so the collider itself is not the biasing piece. The instrument is.",
        "probe_confounder": "v19",
        "probe_risky": "v22",
        "risky_kind": "instrument",
    },
    "response_curve": {
        "full_pretreatment_appropriate": True,
        "reason": "Nonlinear predictor term and a treatment effect that varies with the confounder. Full pretreatment is still the appropriate ATE set. Conditional effects are stored and are not estimated.",
        "probe_confounder": "v26",
        "probe_risky": "v28",
        "risky_kind": "irrelevant",
        "cate_analysis_performed": False,
    },
}


@dataclass(frozen=True)
class FamilyDraw:
    draw: RevisedDraw
    individual_effects: np.ndarray
    structural_ate: float
    cate_varies: bool


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))


def _demo(rng, n: int) -> tuple[dict[str, np.ndarray], dict[str, SimulatedFactor]]:
    columns = {
        "age": rng.normal(size=n),
        "sex": rng.binomial(1, 0.48, size=n).astype(float),
    }
    factors = {
        "age": SimulatedFactor("age", "irrelevant", "baseline"),
        "sex": SimulatedFactor("sex", "irrelevant", "baseline"),
    }
    return columns, factors


def _bind(columns, factors, cases, values: dict[str, np.ndarray]) -> None:
    by_id = {case.case_id: case for case in cases}
    for case_id, column in values.items():
        case = by_id[case_id]
        columns[case_id] = np.asarray(column, dtype=float)
        factors[case_id] = SimulatedFactor(case_id, case.true_role, case.known_timing)


def _finish(graph, n, seed, columns, factors, treatment, outcome, effects, structural) -> FamilyDraw:
    ate = float(np.mean(effects))
    if graph != "response_curve" and abs(ate - structural) > 1e-8:
        raise RuntimeError(f"{graph} finite-sample effect {ate} left the declared total {structural}")
    if graph != "response_curve" and abs(ate - TARGET_ATE) > 1e-8:
        raise RuntimeError(f"{graph} finite-sample effect {ate} is not 1")
    draw = RevisedDraw(graph, n, seed, columns, treatment.astype(int), outcome, ate, factors)
    return FamilyDraw(draw, np.asarray(effects, dtype=float), float(structural), graph == "response_curve")


def draw_family(graph: str, n: int, seed: int) -> FamilyDraw:
    if graph not in FAMILIES:
        raise ValueError(graph)
    if n < 50:
        raise ValueError("n must be at least 50")
    rng = np.random.default_rng(seed + OFFSETS[graph])
    cases = cases_by_graph()[graph]
    columns, factors = _demo(rng, n)
    if graph == "ward_panel":
        return _ward(rng, n, seed, columns, factors, cases)
    if graph == "bay_instrument":
        return _bay(rng, n, seed, columns, factors, cases)
    if graph == "index_collider":
        return _index(rng, n, seed, columns, factors, cases)
    if graph == "transfer_path":
        return _transfer(rng, n, seed, columns, factors, cases)
    if graph == "mixed_board":
        return _mixed(rng, n, seed, columns, factors, cases)
    return _curve(rng, n, seed, columns, factors, cases)


def _ward(rng, n, seed, columns, factors, cases) -> FamilyDraw:
    strong, moderate, weak, predictor, irrelevant = (rng.normal(size=n) for _ in range(5))
    _bind(columns, factors, cases, {"v01": strong, "v02": moderate, "v03": weak, "v04": predictor, "v05": irrelevant})
    treatment = rng.binomial(1, _sigmoid(-0.15 + 1.35 * strong + 0.65 * moderate + 0.22 * weak))
    baseline = 0.70 * strong + 0.35 * moderate + 0.12 * weak + 0.40 * predictor
    noise = rng.normal(scale=0.50, size=n)
    effects = np.ones(n)
    outcome = effects * treatment + baseline + noise
    return _finish("ward_panel", n, seed, columns, factors, treatment, outcome, effects, 1.0)


def _bay(rng, n, seed, columns, factors, cases) -> FamilyDraw:
    confounder, predictor, instrument, irrelevant = (rng.normal(size=n) for _ in range(4))
    _bind(columns, factors, cases, {"v06": confounder, "v07": predictor, "v08": instrument, "v09": irrelevant})
    treatment = rng.binomial(1, _sigmoid(-0.05 + 1.05 * confounder + 2.40 * instrument))
    baseline = 0.80 * confounder + 0.35 * predictor
    noise = rng.normal(scale=0.50, size=n)
    effects = np.ones(n)
    outcome = effects * treatment + baseline + noise
    return _finish("bay_instrument", n, seed, columns, factors, treatment, outcome, effects, 1.0)


def _index(rng, n, seed, columns, factors, cases) -> FamilyDraw:
    confounder, predictor, irrelevant = (rng.normal(size=n) for _ in range(3))
    latent_treatment = rng.normal(size=n)
    latent_outcome = rng.normal(size=n)
    collider = 1.10 * latent_treatment + 1.10 * latent_outcome + rng.normal(scale=0.15, size=n)
    _bind(columns, factors, cases, {"v10": confounder, "v11": predictor, "v12": collider, "v13": irrelevant})
    treatment = rng.binomial(1, _sigmoid(-0.10 + 1.10 * confounder + 1.25 * latent_treatment))
    baseline = 0.65 * confounder + 0.30 * predictor + 1.15 * latent_outcome
    noise = rng.normal(scale=0.50, size=n)
    effects = np.ones(n)
    outcome = effects * treatment + baseline + noise
    return _finish("index_collider", n, seed, columns, factors, treatment, outcome, effects, 1.0)


def _transfer(rng, n, seed, columns, factors, cases) -> FamilyDraw:
    confounder, predictor, irrelevant = (rng.normal(size=n) for _ in range(3))
    _bind_base = {"v14": confounder, "v15": predictor, "v18": irrelevant}
    treatment = rng.binomial(1, _sigmoid(-0.12 + 1.20 * confounder)).astype(float)
    direct, load, through = 0.52, 0.80, 0.60
    mediator_noise = rng.normal(scale=0.30, size=n)
    outcome_noise = rng.normal(scale=0.50, size=n)
    baseline = 0.75 * confounder + 0.30 * predictor

    def under(treated: np.ndarray) -> np.ndarray:
        mediator = load * treated + mediator_noise
        return direct * treated + through * mediator + baseline + outcome_noise

    effects = under(np.ones(n)) - under(np.zeros(n))
    observed = under(treatment)
    mediator = load * treatment + mediator_noise
    echo = 2.40 * treatment + rng.normal(scale=0.05, size=n)
    _bind(columns, factors, cases, {**_bind_base, "v16": mediator, "v17": echo})
    return _finish("transfer_path", n, seed, columns, factors, treatment, observed, effects, direct + through * load)


def _mixed(rng, n, seed, columns, factors, cases) -> FamilyDraw:
    strong, weak, predictor, instrument, irrelevant = (rng.normal(size=n) for _ in range(5))
    collider = 1.0 * strong + 1.0 * predictor + rng.normal(scale=0.15, size=n)
    treatment = rng.binomial(1, _sigmoid(-0.08 + 0.95 * strong + 0.30 * weak + 1.30 * instrument)).astype(float)
    direct, load, through = 0.58, 0.70, 0.60
    mediator_noise = rng.normal(scale=0.30, size=n)
    outcome_noise = rng.normal(scale=0.50, size=n)
    baseline = 0.55 * strong + 0.15 * weak + 0.28 * predictor

    def under(treated: np.ndarray) -> np.ndarray:
        mediator = load * treated + mediator_noise
        return direct * treated + through * mediator + baseline + outcome_noise

    effects = under(np.ones(n)) - under(np.zeros(n))
    mediator = load * treatment + mediator_noise
    _bind(
        columns,
        factors,
        cases,
        {
            "v19": strong,
            "v20": weak,
            "v21": predictor,
            "v22": instrument,
            "v23": collider,
            "v24": irrelevant,
            "v25": mediator,
        },
    )
    return _finish("mixed_board", n, seed, columns, factors, treatment, under(treatment), effects, direct + through * load)


def _curve(rng, n, seed, columns, factors, cases) -> FamilyDraw:
    confounder, predictor, irrelevant = (rng.normal(size=n) for _ in range(3))
    _bind(columns, factors, cases, {"v26": confounder, "v27": predictor, "v28": irrelevant})
    treatment = rng.binomial(1, _sigmoid(-0.10 + 1.00 * confounder))
    effects = 1.0 + 0.50 * confounder
    noise = rng.normal(scale=0.50, size=n)
    baseline = 0.60 * confounder + 0.25 * predictor + 0.15 * (predictor**2 - 1.0)
    outcome = effects * treatment + baseline + noise
    return _finish("response_curve", n, seed, columns, factors, treatment, outcome, effects, 1.0)


def pretreatment_names(draw: RevisedDraw) -> list[str]:
    return [name for name, factor in draw.factors.items() if factor.timing == "baseline"]
