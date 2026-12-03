"""Paraphrased synthetic passages. They do not name the causal role.

Dev and held-out splits use different aliases and different sentences.
A passage may mention an alias in a distractor, so an identifier bonus
cannot separate the relevant sentence by itself.
"""

from __future__ import annotations

from care_trace.evidence.corpus import Passage, synthetic_passage
from care_trace.evidence.graphs import OUTCOME, QUESTION, TREATMENT

# column key -> (dev alias, heldout alias)
ALIASES = {
    "age": ("years since birth", "age in whole years"),
    "sex": ("recorded sex category", "sex entered at admission"),
    "confounder": ("initial clinical load", "arrival neurologic burden"),
    "confounder_b": ("earlier lung disease", "recorded vascular history"),
    "predictor": ("preinjury stamina", "baseline functional reserve"),
    "instrument": ("bed-assignment token", "assigned rehabilitation ward"),
    "noise": ("form batch number", "printer tray code"),
    "mediator": ("day-five walking tally", "week-one mobility score"),
    "collider": ("late chart marker", "chart flag after return"),
    "proxy": ("order-entry clock", "rehabilitation order timestamp"),
    "labs": ("later chemistry draw", "postdecision laboratory panel"),
}


def alias_for(key: str, split: str) -> str:
    dev_alias, heldout_alias = ALIASES[key]
    return dev_alias if split == "dev" else heldout_alias


def hard_query(alias: str) -> str:
    return (
        f"Question: {QUESTION} Treatment: {TREATMENT}. Outcome: {OUTCOME}. "
        f"Candidate variable: {alias}. "
        "Measurement timing: does the passage place this measure before the rehabilitation decision?"
    )


def _clear_text(key: str, alias: str, split: str) -> str:
    """Wording that states a relationship without the role name or the old cue list."""
    if split == "dev":
        bank = {
            "confounder": (
                f"The {alias} is entered before a rehabilitation decision. "
                "Heavier values show up more often when rehabilitation starts early, "
                "and those same patients more often come back to hospital within 30 days."
            ),
            "confounder_b": (
                f"The {alias} is already on the record before rehabilitation is chosen. "
                "It moves both the chance of an early start and the chance of a 30-day return."
            ),
            "predictor": (
                f"The {alias} is known before rehabilitation. "
                "It moves the chance of a 30-day return. "
                "The note never connects it to who begins rehabilitation."
            ),
            "instrument": (
                f"The {alias} is fixed before rehabilitation is chosen and shifts which patients start early. "
                "No route is described from this token to a 30-day return except through that start."
            ),
            "noise": (
                f"The {alias} is a baseline office field. "
                "The note never connects it to rehabilitation or to a 30-day return."
            ),
            "mediator": (
                f"The {alias} is scored after rehabilitation has begun. "
                "An early start moves this tally, and the tally moves the chance of a later return."
            ),
            "collider": (
                f"The {alias} is written only once the rehabilitation decision and the 30-day return are both already known. "
                "Each of those two events moves the marker."
            ),
            "proxy": (
                f"The {alias} is created after the rehabilitation decision and stays nearly aligned with whether an early start happened."
            ),
            "labs": (
                f"The {alias} is drawn after rehabilitation has begun and moves in step with who returns within 30 days. "
                "It is not described as a reason the decision was made."
            ),
            "age": f"The {alias} is named in the file. No clock and no link to rehabilitation or return are given.",
            "sex": f"The {alias} is named in the file. No clock and no link to rehabilitation or return are given.",
        }
    else:
        bank = {
            "confounder": (
                f"Before anyone chooses rehabilitation, staff record the {alias}. "
                "Patients with a heavier value more often start rehabilitation in the first days, "
                "and they more often reappear at the hospital inside a month."
            ),
            "confounder_b": (
                f"The {alias} predates the rehabilitation choice. "
                "It shifts both an early start and a return inside 30 days."
            ),
            "predictor": (
                f"Clinicians know the {alias} before any rehabilitation plan. "
                "It shifts who comes back inside a month. "
                "The writeup draws no connection to who is offered an early start."
            ),
            "instrument": (
                f"The {alias} is set before the rehabilitation choice and changes which patients start early. "
                "The writeup gives no route to a 30-day return except by way of that start."
            ),
            "noise": (
                f"The {alias} is an office placeholder from before admission decisions. "
                "The writeup draws no connection to rehabilitation or to coming back."
            ),
            "mediator": (
                f"After rehabilitation has started, staff compute the {alias}. "
                "An early start shifts this score, and the score shifts who comes back inside a month."
            ),
            "collider": (
                f"The {alias} is added after the rehabilitation choice and after any 30-day return are both finished. "
                "Those two events each shift the flag."
            ),
            "proxy": (
                f"The {alias} is stamped after the rehabilitation choice and lines up almost exactly with whether rehabilitation started early."
            ),
            "labs": (
                f"The {alias} is collected after rehabilitation starts and rises and falls with 30-day return. "
                "The writeup does not present it as a reason for the original choice."
            ),
            "age": f"The {alias} is listed. The file gives neither a clock nor a link to rehabilitation or return.",
            "sex": f"The {alias} is listed. The file gives neither a clock nor a link to rehabilitation or return.",
        }
    return bank[key]


def _evidence_text(key: str, alias: str, split: str, evidence: str) -> str:
    if evidence == "clear":
        return _clear_text(key, alias, split)
    if evidence == "association":
        return (
            f"A printed table places higher {alias} beside higher counts of 30-day return. "
            "The note gives no order between them and does not say that one produces the other."
        )
    if evidence == "temporal":
        return (
            f"The {alias} is discussed without a clock. "
            "It is not stated whether it was known before rehabilitation or only afterward."
        )
    if evidence == "insufficient":
        return (
            f"The {alias} is named in the file. "
            "No timing and no link to rehabilitation or return are stated."
        )
    if evidence == "conflict":
        return _clear_text(key if key in ALIASES else "confounder", alias, split)
    raise ValueError(evidence)


def _conflict_reply(alias: str) -> str:
    return (
        f"A later paragraph says the {alias} was added after discharge and after any return visit, "
        "which disagrees with the earlier timing."
    )


def _distractor(alias: str, passage_id: str, variable: str, corpus: str) -> Passage:
    return synthetic_passage(
        passage_id,
        variable,
        (
            f"In a methods note about a different injury cohort, the {alias} is quoted as an example label. "
            "That note is not about this rehabilitation decision or this 30-day return."
        ),
        corpus,
    )


def build_passages(structure: str, split: str, factors: dict) -> list[Passage]:
    corpus = f"{split}-{structure}"
    passages: list[Passage] = []
    for name, factor in factors.items():
        alias = alias_for(factor.key, split)
        kind = factor.evidence
        passages.append(
            synthetic_passage(
                f"{corpus}:{name}:relevant",
                name,
                _evidence_text(factor.key, alias, split, "clear" if kind == "conflict" else kind),
                corpus,
            )
        )
        if kind == "conflict":
            passages.append(
                synthetic_passage(
                    f"{corpus}:{name}:conflict",
                    name,
                    _conflict_reply(alias),
                    corpus,
                )
            )
        passages.append(
            _distractor(alias, f"{corpus}:{name}:distractor", "", corpus)
        )
    return passages


def evidence_label(role: str, evidence: str) -> str:
    """Label supported by the text. Conflict and non-causal notes abstain."""
    if evidence != "clear":
        return "unknown"
    return role
