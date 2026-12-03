"""New development and held-out cases with no role-bearing identifiers.

Ground-truth roles stay on the case record and are not copied into ids,
filenames, passage ids, queries, or prompt text. These passages are new.
They are not the previous held-out corpus, and they were not edited against
that corpus's treatment-effect errors.
"""

from __future__ import annotations

from dataclasses import dataclass

FORBIDDEN_TOKENS = (
    "confounder",
    "outcome_predictor",
    "instrument",
    "mediator",
    "collider",
    "irrelevant",
    "proxy",
    "leakage",
    "ground truth",
    "ground-truth",
)


@dataclass(frozen=True)
class EvidencePassage:
    passage_id: str
    text: str
    supports: bool


@dataclass(frozen=True)
class VariableCase:
    case_id: str
    split: str
    display_name: str
    description: str
    known_timing: str
    true_role: str
    passages: tuple[EvidencePassage, ...]

    def supporting_ids(self) -> set[str]:
        return {passage.passage_id for passage in self.passages if passage.supports}

    def model_facing_text(self) -> str:
        parts = [self.case_id, self.display_name, self.description, self.query()]
        parts.extend(passage.passage_id for passage in self.passages)
        parts.extend(passage.text for passage in self.passages)
        return "\n".join(parts).lower()

    def query(self) -> str:
        return (
            "Question: Does starting rehabilitation within 3 days of traumatic brain injury "
            "change 30-day readmission or death among hospitalized adults? "
            f"Candidate variable {self.case_id}: {self.display_name}. {self.description} "
            f"Chart clock: {self.clock_phrase()}."
        )

    def clock_phrase(self) -> str:
        if self.known_timing == "baseline":
            return "recorded before the rehabilitation decision"
        if self.known_timing == "post_treatment":
            return "recorded after the rehabilitation decision"
        return "the chart does not state when this was recorded"


def _passages(case_number: int, relevant: str, other_name: str) -> tuple[EvidencePassage, ...]:
    stem = f"p{case_number:02d}"
    return (
        EvidencePassage(f"{stem}a", relevant, True),
        EvidencePassage(
            f"{stem}b",
            (
                f"A methods appendix from another hospital quotes {other_name} as a column label. "
                "That appendix is not about this rehabilitation decision or this 30-day return."
            ),
            False,
        ),
        EvidencePassage(
            f"{stem}c",
            "A shipping log lists crate counts, tide times, and warehouse temperatures.",
            False,
        ),
    )


def _case(
    number: int,
    split: str,
    display_name: str,
    description: str,
    known_timing: str,
    true_role: str,
    relevant: str,
    other_name: str,
) -> VariableCase:
    prefix = "c" if split == "development" else "h"
    return VariableCase(
        case_id=f"{prefix}{number:02d}",
        split=split,
        display_name=display_name,
        description=description,
        known_timing=known_timing,
        true_role=true_role,
        passages=_passages(number if split == "development" else number + 100, relevant, other_name),
    )


_DEV_ROWS = (
    (1, "admission Glasgow eye subscore", "The eye-opening component recorded at arrival.", "baseline", "confounder",
     "Before anyone chooses rehabilitation, staff record the admission Glasgow eye subscore. Patients with a lower value more often start rehabilitation in the first days, and they more often reappear at the hospital inside a month."),
    (2, "arrival oxygen saturation", "Pulse-oximeter reading in the emergency bay.", "baseline", "confounder",
     "The arrival oxygen saturation is written before the rehabilitation choice. A lower reading is more common among patients who start early, and those patients more often return inside 30 days."),
    (3, "first lactate", "The first lactate after arrival.", "baseline", "confounder",
     "Staff file the first lactate before rehabilitation is chosen. Higher values show up more often with an early start and with a return inside a month."),
    (4, "pupil reactivity at intake", "Whether the pupils reacted when the patient arrived.", "baseline", "confounder",
     "Pupil reactivity at intake is noted before the rehabilitation decision. Absent reactivity is more common when rehabilitation starts early and when the patient returns inside 30 days."),
    (5, "admission hematocrit", "The first hematocrit in the arrival panel.", "baseline", "confounder",
     "The admission hematocrit is resulted before rehabilitation is chosen. Lower values accompany both an early start and a 30-day return."),
    (6, "midline shift on arrival scan", "Millimeters of midline shift on the first head scan.", "baseline", "confounder",
     "The midline shift on the arrival scan is measured before rehabilitation is chosen. Larger shifts are more common with an early start and with return inside a month."),
    (7, "preinjury walking distance", "How far the patient usually walked before the injury.", "baseline", "outcome_predictor",
     "Clinicians know the preinjury walking distance before any rehabilitation plan. It shifts who comes back inside a month. The note never connects it to who is offered an early start."),
    (8, "home stair count", "The number of stairs at the patient's home.", "baseline", "outcome_predictor",
     "The home stair count is known before rehabilitation. It shifts the chance of a 30-day return. The writeup draws no connection to who begins early."),
    (9, "baseline hemoglobin", "Hemoglobin from the year before this admission.", "baseline", "outcome_predictor",
     "Baseline hemoglobin is already on the outpatient record. It shifts who returns inside a month. Nothing in the note ties it to the rehabilitation start."),
    (10, "usual sleep hours", "Typical hours of sleep before the injury.", "baseline", "outcome_predictor",
     "Usual sleep hours are recorded from the family before rehabilitation planning. They shift 30-day return. The note does not tie them to who starts early."),
    (11, "preinjury employment", "Whether the patient was working before the injury.", "baseline", "outcome_predictor",
     "Preinjury employment is known before the rehabilitation plan. It shifts who comes back inside a month. The note never links it to an early start."),
    (12, "years of schooling", "Completed years of school.", "baseline", "outcome_predictor",
     "Years of schooling are on the intake form before rehabilitation is chosen. They shift 30-day return and are not tied to who starts early."),
    (13, "assigned nursing unit", "The unit number written when the bed was assigned.", "baseline", "instrument",
     "The assigned nursing unit is fixed before rehabilitation is chosen and changes which patients start early. The writeup gives no route to a 30-day return except by way of that start."),
    (14, "admitting service code", "The service code entered by bed control.", "baseline", "instrument",
     "The admitting service code is set before the rehabilitation choice and changes who starts early. No path to a 30-day return is described except through that start."),
    (15, "weekend arrival flag", "Whether arrival occurred on a Saturday or Sunday.", "baseline", "instrument",
     "The weekend arrival flag is known before rehabilitation is chosen and shifts who starts early. The note gives no route to return inside a month except through that start."),
    (16, "attending rotation slot", "Which attending block was on the schedule.", "baseline", "instrument",
     "The attending rotation slot is fixed before the rehabilitation choice and changes which patients start early. Return inside 30 days is not given any other route."),
    (17, "transport crew identifier", "The crew number on the transfer form.", "baseline", "instrument",
     "The transport crew identifier is stamped before rehabilitation is chosen and shifts who starts early. The note describes no path to a 30-day return except through that start."),
    (18, "day-four step count", "Steps counted on hospital day four.", "post_treatment", "mediator",
     "After rehabilitation has started, staff record the day-four step count. An early start shifts this count, and the count shifts who comes back inside a month."),
    (19, "week-one grip strength", "Grip strength measured in the first week.", "post_treatment", "mediator",
     "Week-one grip strength is measured after rehabilitation has begun. An early start shifts the strength, and the strength shifts 30-day return."),
    (20, "session attendance count", "How many rehabilitation sessions occurred in week one.", "post_treatment", "mediator",
     "The session attendance count is tallied after rehabilitation starts. An early start shifts the tally, and the tally shifts who returns inside a month."),
    (21, "day-six pain score", "Pain score written on hospital day six.", "post_treatment", "mediator",
     "The day-six pain score is entered after rehabilitation has started. An early start shifts the score, and the score shifts 30-day return."),
    (22, "first therapy note length", "Word count of the first therapy progress note.", "post_treatment", "mediator",
     "The first therapy note length is produced after rehabilitation begins. An early start shifts the length, and the length shifts who comes back inside a month."),
    (23, "chart flag after return", "A flag added once any return visit is known.", "post_treatment", "collider",
     "The chart flag after return is added only once the rehabilitation choice and any 30-day return are both finished. Those two events each shift the flag."),
    (24, "discharge summary addendum", "An addendum written after a return is known.", "post_treatment", "collider",
     "The discharge summary addendum is filed after the rehabilitation choice and after any 30-day return. Both events move the addendum."),
    (25, "late coding amendment", "A coding change entered after the return window.", "post_treatment", "collider",
     "The late coding amendment is entered after rehabilitation was chosen and after any return inside 30 days. Each of those events shifts the amendment."),
    (26, "quality review marker", "A review marker placed after the outcome window.", "post_treatment", "collider",
     "The quality review marker is placed after the rehabilitation decision and after any 30-day return are both complete. Both events shift the marker."),
    (27, "combined intake index", "An index formed from the arrival laboratory panel and the preinjury activity note.", "baseline", "collider",
     "Staff compute the combined intake index before rehabilitation by merging the arrival laboratory panel with the preinjury activity note. Each of those two earlier records moves the index. The note does not say the index itself changes who starts early or who returns."),
    (28, "dual-source intake product", "A product of the arrival scan measurement and the home stair count.", "baseline", "collider",
     "The dual-source intake product is calculated before rehabilitation from the arrival scan measurement and the home stair count. Both source records move the product. The writeup does not give the product its own path to the start or to return."),
    (29, "paired intake ratio", "A ratio of the first lactate to years of schooling.", "baseline", "collider",
     "The paired intake ratio is filled in before the rehabilitation decision from the first lactate and from years of schooling. Each source moves the ratio. The note gives the ratio no separate path to an early start or a 30-day return."),
    (30, "cross-form intake marker", "A marker copied from the arrival oxygen reading and the preinjury employment field.", "baseline", "collider",
     "The cross-form intake marker is created before rehabilitation from the arrival oxygen reading and the preinjury employment field. Both fields move the marker. The marker is not given its own link to who starts or who returns."),
    (31, "printer tray code", "The tray code on the admission packet.", "baseline", "irrelevant",
     "The printer tray code is an office field from before the rehabilitation decision. The writeup draws no connection to rehabilitation or to coming back."),
    (32, "form batch number", "The batch number printed on the intake packet.", "baseline", "irrelevant",
     "The form batch number is stamped before rehabilitation is chosen. The note never connects it to an early start or to a 30-day return."),
    (33, "scanner device tag", "The tag of the scanner that copied the packet.", "baseline", "irrelevant",
     "The scanner device tag is recorded before the rehabilitation decision. No link is stated to who starts early or who returns."),
    (34, "envelope color", "The color of the paper chart envelope.", "baseline", "irrelevant",
     "Envelope color is noted before rehabilitation is chosen. The writeup draws no connection to the start or to return."),
    (35, "page staple count", "How many staples were in the arrival packet.", "baseline", "irrelevant",
     "The page staple count is an office detail from before the rehabilitation decision. It is not connected to who starts early or who returns."),
    (36, "nickname on the wristband", "A nickname written on the identification band.", "unknown", "unknown",
     "The nickname on the wristband is listed. The file gives neither a clock nor a link to rehabilitation or return."),
    (37, "preferred pharmacy", "The pharmacy name copied from an old card.", "unknown", "unknown",
     "Preferred pharmacy is named in the file. No timing and no link to rehabilitation or return are stated."),
    (38, "emergency contact city", "The city of the listed emergency contact.", "unknown", "unknown",
     "The emergency contact city appears on the face sheet. The file does not say when it was confirmed or whether it relates to rehabilitation or return."),
    (39, "prior hospital logo", "The logo of a hospital named in an old note.", "unknown", "unknown",
     "A prior hospital logo is mentioned. The note gives no clock and no link to this rehabilitation decision or to 30-day return."),
    (40, "middle initial", "The middle initial on the face sheet.", "unknown", "unknown",
     "The middle initial is printed on the face sheet. No timing and no link to rehabilitation or return are stated."),
)


def development_cases() -> tuple[VariableCase, ...]:
    cases = []
    for number, display, description, timing, role, relevant in _DEV_ROWS:
        other = _DEV_ROWS[(number) % 40][1]
        cases.append(_case(number, "development", display, description, timing, role, relevant, other))
    return tuple(cases)


_HELD_ROWS = (
    (1, "arrival motor subscore", "The motor component of the arrival examination.", "baseline", "confounder",
     "Before rehabilitation is chosen, staff record the arrival motor subscore. A lower value is more common among patients who start early and among those who return inside a month."),
    (2, "preinjury community trips", "How often the patient left home in a usual week.", "baseline", "outcome_predictor",
     "Preinjury community trips are known before any rehabilitation plan. They shift who returns inside a month. The note never connects them to who starts early."),
    (3, "bed-board sequence", "The sequence number issued by bed control.", "baseline", "instrument",
     "The bed-board sequence is issued before rehabilitation is chosen and changes which patients start early. The writeup gives no route to a 30-day return except through that start."),
    (4, "two-field arrival product", "A product of the arrival motor subscore and preinjury community trips, computed before the decision.", "baseline", "collider",
     "The two-field arrival product is computed before rehabilitation from the arrival motor subscore and from preinjury community trips. Each of those records moves the product. The product is not given its own path to the start or to return."),
    (5, "day-five transfer count", "Transfers practiced on hospital day five.", "post_treatment", "mediator",
     "After rehabilitation has started, staff count day-five transfers. An early start shifts the count, and the count shifts who comes back inside a month."),
    (6, "packet ink color", "The ink color on the arrival packet.", "baseline", "irrelevant",
     "Packet ink color is an office detail from before the rehabilitation decision. The note draws no connection to an early start or to return."),
    (7, "second arrival lactate", "Another lactate drawn before the rehabilitation order.", "baseline", "confounder",
     "The second arrival lactate is filed before rehabilitation is chosen. Higher values accompany both an early start and a return inside 30 days."),
    (8, "sibling count", "The number of siblings on the face sheet.", "baseline", "outcome_predictor",
     "Sibling count is known before rehabilitation planning. It shifts 30-day return. The note does not tie it to who starts early."),
    (9, "dispatcher desk number", "The desk that took the transfer call.", "baseline", "instrument",
     "The dispatcher desk number is fixed before rehabilitation is chosen and changes who starts early. No other route to a 30-day return is described."),
    (10, "blended face-sheet index", "An index blending the second arrival lactate with sibling count before the decision.", "baseline", "collider",
     "The blended face-sheet index is built before rehabilitation from the second arrival lactate and from sibling count. Both sources move the index. The index has no separate path to the start or to return."),
)


def heldout_cases() -> tuple[VariableCase, ...]:
    cases = []
    for number, display, description, timing, role, relevant in _HELD_ROWS:
        other = _HELD_ROWS[number % len(_HELD_ROWS)][1]
        cases.append(_case(number, "heldout", display, description, timing, role, relevant, other))
    return tuple(cases)


def should_adjust(case: VariableCase) -> bool:
    """Evaluation target. Not shown to the model."""
    return case.known_timing == "baseline" and case.true_role in {"confounder", "outcome_predictor"}


def leakage_hits(cases: tuple[VariableCase, ...]) -> list[str]:
    hits = []
    for case in cases:
        text = case.model_facing_text()
        for token in FORBIDDEN_TOKENS:
            if token in text:
                hits.append(f"{case.case_id}:{token}")
    return hits
