"""Static synthetic graphs for feature-selection experiments.

Ground-truth roles stay on the draw. Retrieval and role classification
receive variable names and passages only.

The average treatment effect is the mean difference of the two potential
outcomes under shared noise. The mediator path is part of that total effect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from care_trace.evidence.corpus import Passage, synthetic_passage

QUESTION = (
    "Does starting rehabilitation within 3 days of traumatic brain injury "
    "change 30-day readmission or death among hospitalized adults?"
)
TREATMENT = "early rehabilitation within 3 days"
OUTCOME = "30-day readmission or death"


@dataclass(frozen=True)
class VariableTruth:
    name: str
    role: str
    timing: str


@dataclass(frozen=True)
class GraphDraw:
    name: str
    columns: dict[str, np.ndarray]
    treatment: np.ndarray
    outcome: np.ndarray
    ate: float
    truth: dict[str, VariableTruth]
    passages: list[Passage]


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))


_CUES = {
    "confounder": (
        "Measured before the rehabilitation decision. Patients with higher "
        "values are more likely to receive early rehabilitation and more "
        "likely to be readmitted."
    ),
    "outcome_predictor": (
        "Measured before the rehabilitation decision. Higher values raise "
        "readmission risk. The passage does not link it to who receives "
        "rehabilitation."
    ),
    "instrument": (
        "Measured before the rehabilitation decision. It changes who receives "
        "early rehabilitation. The passage gives no path to readmission "
        "except through rehabilitation."
    ),
    "mediator": (
        "Recorded after rehabilitation has started. Rehabilitation changes "
        "this measure, and this measure changes later readmission."
    ),
    "collider": (
        "Recorded after rehabilitation and after the readmission outcome. "
        "Both the treatment and the outcome change this measure."
    ),
    "irrelevant": (
        "A baseline record. The passage states no link to early "
        "rehabilitation or readmission."
    ),
    "unknown": (
        "The variable is mentioned. The passage does not state when it was "
        "measured or whether it affects treatment or outcome."
    ),
    "leak": (
        "Collected after rehabilitation starts. It tracks the later outcome. "
        "The passage does not describe a common cause of treatment and outcome."
    ),
    "proxy": (
        "This measure strongly tracks whether early rehabilitation was given. "
        "It is recorded after the decision."
    ),
}


def _texts(graph_name: str, names: dict[str, str]) -> list[Passage]:
    """Two distractors per variable sit beside one relevant passage."""
    passages: list[Passage] = []
    relevant = {
        names["severity"]: _CUES["confounder"],
        names["comorbidity"]: _CUES["confounder"],
        names["predictor"]: _CUES["outcome_predictor"],
        names["site"]: _CUES["instrument"],
        names["noise"]: _CUES["irrelevant"],
        names["function"]: _CUES["mediator"],
        names["note"]: _CUES["collider"],
        names["labs"]: _CUES["leak"],
        names["proxy"]: _CUES["proxy"],
        names["age"]: _CUES["unknown"],
        names["sex"]: _CUES["irrelevant"],
    }
    for variable, body in relevant.items():
        passages.append(
            synthetic_passage(
                f"{graph_name}:{variable}:relevant",
                variable,
                f"Variable {variable}. {body}",
                graph_name,
            )
        )
        for distractor in (1, 2):
            passages.append(
                synthetic_passage(
                    f"{graph_name}:{variable}:distractor:{distractor}",
                    "",
                    (
                        f"Unrelated note {distractor} about shipping schedules, "
                        "warehouse counts, and tide tables."
                    ),
                    graph_name,
                )
            )
    return passages


def _names(prefix: str) -> dict[str, str]:
    keys = (
        "age",
        "sex",
        "severity",
        "comorbidity",
        "predictor",
        "site",
        "noise",
        "function",
        "note",
        "labs",
        "proxy",
    )
    return {key: f"{prefix}_{key}" for key in keys}


def _truth_for(names: dict[str, str]) -> dict[str, VariableTruth]:
    mapping = {
        "age": ("unknown", "unknown"),
        "sex": ("irrelevant", "baseline"),
        "severity": ("confounder", "baseline"),
        "comorbidity": ("confounder", "baseline"),
        "predictor": ("outcome_predictor", "baseline"),
        "site": ("instrument", "baseline"),
        "noise": ("irrelevant", "baseline"),
        "function": ("mediator", "post_treatment"),
        "note": ("collider", "post_treatment"),
        "labs": ("outcome_predictor", "post_treatment"),
        "proxy": ("irrelevant", "post_treatment"),
    }
    return {
        names[key]: VariableTruth(names[key], role, timing)
        for key, (role, timing) in mapping.items()
    }


def draw_graph(name: str, n: int, seed: int) -> GraphDraw:
    """Draw one static graph. `dev` and `heldout` do not share coefficients."""
    if name not in {"dev", "heldout"}:
        raise ValueError("graph name must be dev or heldout")
    if name == "dev":
        prefix = "d"
        tau = 1.0
        treat_severity = 1.25
        treat_comorbidity = 0.35
        treat_site = 1.15
        outcome_severity = 1.7
        outcome_comorbidity = 0.45
        outcome_predictor = 1.15
        mediator_treatment = 0.85
        mediator_outcome = 0.7
    else:
        prefix = "h"
        tau = 1.35
        treat_severity = 1.55
        treat_comorbidity = 0.25
        treat_site = 0.95
        outcome_severity = 2.1
        outcome_comorbidity = 0.3
        outcome_predictor = 0.85
        mediator_treatment = 0.55
        mediator_outcome = 0.9

    names = _names(prefix)
    rng = np.random.default_rng(seed)
    age = rng.normal(size=n)
    sex = rng.binomial(1, 0.5, size=n).astype(float)
    severity = rng.normal(size=n)
    comorbidity = 0.75 * severity + rng.normal(scale=0.45, size=n)
    predictor = rng.normal(size=n)
    site = rng.normal(size=n)
    noise = rng.normal(size=n)
    propensity = _sigmoid(
        -0.15
        + treat_severity * severity
        + treat_comorbidity * comorbidity
        + treat_site * site
    )
    treatment = rng.binomial(1, propensity).astype(int)
    mediator_noise = rng.normal(scale=0.35, size=n)
    outcome_noise = rng.normal(scale=0.55, size=n)

    def potential(treated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        function = mediator_treatment * treated + mediator_noise
        outcome = (
            tau * treated
            + outcome_severity * severity
            + outcome_comorbidity * comorbidity
            + outcome_predictor * predictor
            + mediator_outcome * function
            + outcome_noise
        )
        return function, outcome

    _, outcome_1 = potential(np.ones(n))
    _, outcome_0 = potential(np.zeros(n))
    ate = float(np.mean(outcome_1 - outcome_0))
    _, observed_outcome = potential(treatment.astype(float))
    note = 0.95 * treatment + 0.45 * observed_outcome + rng.normal(scale=0.25, size=n)
    labs = 0.25 * treatment + 1.05 * observed_outcome + rng.normal(scale=0.3, size=n)
    proxy = 2.4 * treatment + rng.normal(scale=0.12, size=n)
    columns = {
        names["age"]: age,
        names["sex"]: sex,
        names["severity"]: severity,
        names["comorbidity"]: comorbidity,
        names["predictor"]: predictor,
        names["site"]: site,
        names["noise"]: noise,
        names["function"]: mediator_treatment * treatment + mediator_noise,
        names["note"]: note,
        names["labs"]: labs,
        names["proxy"]: proxy,
    }
    expected = tau + mediator_outcome * mediator_treatment
    if abs(ate - expected) > 1e-8:
        raise RuntimeError("potential-outcome contrast does not match the structural effect")
    return GraphDraw(
        name=name,
        columns=columns,
        treatment=treatment,
        outcome=observed_outcome,
        ate=ate,
        truth=_truth_for(names),
        passages=_texts(name, names),
    )


def baseline_names(draw: GraphDraw) -> list[str]:
    return [name for name, spec in draw.truth.items() if spec.timing == "baseline"]


def demographic_names(draw: GraphDraw) -> list[str]:
    return [name for name in draw.columns if name.endswith("_age") or name.endswith("_sex")]


def oracle_names(draw: GraphDraw) -> list[str]:
    return [
        name
        for name, spec in draw.truth.items()
        if spec.role == "confounder" and spec.timing == "baseline"
    ]
