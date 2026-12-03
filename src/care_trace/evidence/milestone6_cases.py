"""Fresh Milestone 6 variables. Identifiers do not reuse c01–c40 or h01–h10.

Passages describe the chart in clinical language. They do not contain the
role names. The prompt text is the frozen Milestone 5 prompt.
"""

from __future__ import annotations

from care_trace.evidence.revised_cases import EvidencePassage, VariableCase

# Executable freeze. Coefficients live in milestone6_simulation.FROZEN_SPEC.
# These rows were written before any Milestone 6 treatment-effect fit.
_ROWS = (
    ("ward_panel", "v01", "second-day sodium", "The serum sodium on hospital day two.", "baseline", "confounder",
     "Second-day sodium is on the chart before rehabilitation is chosen. A lower value is more common among patients who start early, and those patients more often return inside 30 days."),
    ("ward_panel", "v02", "arrival platelet count", "The platelet count in the arrival panel.", "baseline", "confounder",
     "The arrival platelet count is filed before the rehabilitation choice. A lower count is more common with an early start and with a return inside a month."),
    ("ward_panel", "v03", "preinjury walking distance", "How far the patient usually walked outside.", "baseline", "confounder",
     "Preinjury walking distance is known before the rehabilitation decision. A shorter distance is somewhat more common among patients who start early and among those who return inside a month."),
    ("ward_panel", "v04", "years of schooling", "Years of school completed, from the face sheet.", "baseline", "outcome_predictor",
     "Years of schooling are known before rehabilitation planning. They shift who returns inside 30 days. The note does not tie schooling to who starts early."),
    ("ward_panel", "v05", "form barcode shade", "The shade of the barcode on the arrival form.", "baseline", "irrelevant",
     "The form barcode shade is an office detail from before the rehabilitation decision. The note draws no connection to an early start or to return."),
    ("bay_instrument", "v06", "first pupil size", "The pupil size recorded at intake.", "baseline", "confounder",
     "First pupil size is written before rehabilitation is chosen. A larger size is more common when rehabilitation starts early and when the patient returns inside 30 days."),
    ("bay_instrument", "v07", "home stair count", "The number of stairs at the patient's home.", "baseline", "outcome_predictor",
     "Home stair count is known before rehabilitation planning. It shifts 30-day return. The note does not tie the stairs to who starts early."),
    ("bay_instrument", "v08", "ambulance bay number", "The bay the ambulance was assigned.", "baseline", "instrument",
     "The ambulance bay number is assigned before rehabilitation is chosen and changes which patients start early. The note gives no route from that bay number to a 30-day return except through the start itself."),
    ("bay_instrument", "v09", "printer tray letter", "The letter of the tray that printed the face sheet.", "baseline", "irrelevant",
     "The printer tray letter is an office detail from before the rehabilitation decision. The note draws no connection to an early start or to return."),
    ("index_collider", "v10", "arrival glucose", "The first glucose after arrival.", "baseline", "confounder",
     "Arrival glucose is filed before rehabilitation is chosen. A higher value is more common with an early start and with a return inside a month."),
    ("index_collider", "v11", "usual sleep hours", "Typical hours of sleep before the injury.", "baseline", "outcome_predictor",
     "Usual sleep hours are known before rehabilitation planning. They shift 30-day return. The note does not tie sleep hours to who starts early."),
    ("index_collider", "v12", "blended intake index", "An index filed from the intake desk before the order.", "baseline", "collider",
     "The blended intake index is computed before the rehabilitation order. It moves when two conditions that are not written in this chart move. The index is not described as having its own link to the early start or to a 30-day return."),
    ("index_collider", "v13", "wristband font", "The font used on the wristband.", "baseline", "irrelevant",
     "The wristband font is an office detail from before the rehabilitation decision. The note draws no connection to an early start or to return."),
    ("transfer_path", "v14", "baseline pain score", "The pain score recorded before the rehabilitation order.", "baseline", "confounder",
     "The baseline pain score is written before rehabilitation is chosen. A higher score is more common among patients who start early and among those who return inside 30 days."),
    ("transfer_path", "v15", "pet at home", "Whether a pet lives in the patient's home.", "baseline", "outcome_predictor",
     "Pet at home is known before rehabilitation planning. It shifts 30-day return. The note does not tie the pet to who starts early."),
    ("transfer_path", "v16", "day-four therapy minutes", "Minutes of therapy on hospital day four.", "post_treatment", "mediator",
     "After rehabilitation has started, staff record day-four therapy minutes. An early start shifts the minutes, and the minutes shift who comes back inside a month."),
    ("transfer_path", "v17", "order echo stamp", "A flowsheet stamp written after the rehabilitation order.", "post_treatment", "post_treatment_copy",
     "After the rehabilitation order is placed, the order system stamps a copy of that start decision into the flowsheet. The stamp tracks the start. The note does not give the stamp a separate route to 30-day return."),
    ("transfer_path", "v18", "clipboard clip color", "The color of the clip on the bedside clipboard.", "baseline", "irrelevant",
     "The clipboard clip color is an office detail from before the rehabilitation decision. The note draws no connection to an early start or to return."),
    ("mixed_board", "v19", "intake hemoglobin", "Hemoglobin on the intake panel.", "baseline", "confounder",
     "Intake hemoglobin is filed before rehabilitation is chosen. A lower value is more common with an early start and with a return inside a month."),
    ("mixed_board", "v20", "arrival temperature", "The temperature recorded at arrival.", "baseline", "confounder",
     "Arrival temperature is written before the rehabilitation decision. A higher temperature is somewhat more common among patients who start early and among those who return inside a month."),
    ("mixed_board", "v21", "employment hours", "Usual weekly hours of paid work before the injury.", "baseline", "outcome_predictor",
     "Employment hours are known before rehabilitation planning. They shift 30-day return. The note does not tie the hours to who starts early."),
    ("mixed_board", "v22", "scheduler queue slot", "The slot number issued by the therapy scheduler.", "baseline", "instrument",
     "The scheduler queue slot is issued before rehabilitation is chosen and changes who starts early. No other route to a 30-day return is described."),
    ("mixed_board", "v23", "two-field board product", "A product of intake hemoglobin and employment hours, computed before the decision.", "baseline", "collider",
     "The two-field board product is computed before rehabilitation from the intake hemoglobin and from employment hours. Each of those records moves the product. The product is not given its own path to the start or to return."),
    ("mixed_board", "v24", "stamp ink color", "The ink color of the unit stamp.", "baseline", "irrelevant",
     "The stamp ink color is an office detail from before the rehabilitation decision. The note draws no connection to an early start or to return."),
    ("mixed_board", "v25", "day-three sitting count", "Times the patient sat at the edge of the bed on day three.", "post_treatment", "mediator",
     "After rehabilitation has started, staff count day-three sitting episodes. An early start shifts the count, and the count shifts who comes back inside a month."),
    ("response_curve", "v26", "baseline fibrinogen", "Fibrinogen drawn before the rehabilitation order.", "baseline", "confounder",
     "Baseline fibrinogen is filed before the rehabilitation decision. A higher value is more common among patients who start early and among those who return inside a month. The gap in 30-day return between an early start and a later start is wider when fibrinogen is high."),
    ("response_curve", "v27", "prior address count", "How many addresses are listed for the five years before injury.", "baseline", "outcome_predictor",
     "The prior address count is known before rehabilitation planning. It shifts 30-day return, and the shift is stronger at the high end of the count than a straight line would suggest. The note does not tie the count to who starts early."),
    ("response_curve", "v28", "margin width", "The width of the margin on the printed face sheet.", "baseline", "irrelevant",
     "The margin width is an office detail from before the rehabilitation decision. The note draws no connection to an early start or to return."),
)


def _passages(case_id: str, relevant: str, other_name: str) -> tuple[EvidencePassage, ...]:
    return (
        EvidencePassage(f"{case_id}a", relevant, True),
        EvidencePassage(
            f"{case_id}b",
            (
                f"A methods appendix from another hospital quotes {other_name} as a column label. "
                "That appendix is not about this rehabilitation decision or this 30-day return."
            ),
            False,
        ),
        EvidencePassage(
            f"{case_id}c",
            "A shipping log lists crate counts, tide times, and warehouse temperatures.",
            False,
        ),
    )


def milestone6_cases() -> tuple[VariableCase, ...]:
    cases = []
    names = [row[2] for row in _ROWS]
    for index, (graph, case_id, display, description, timing, role, relevant) in enumerate(_ROWS):
        other = names[(index + 3) % len(names)]
        cases.append(
            VariableCase(
                case_id=case_id,
                split="milestone6",
                display_name=display,
                description=description,
                known_timing=timing,
                true_role=role,
                passages=_passages(case_id, relevant, other),
            )
        )
    return tuple(cases)


def cases_by_graph() -> dict[str, tuple[VariableCase, ...]]:
    grouped: dict[str, list[VariableCase]] = {}
    by_id = {case.case_id: case for case in milestone6_cases()}
    for graph, case_id, *_rest in _ROWS:
        grouped.setdefault(graph, []).append(by_id[case_id])
    return {graph: tuple(items) for graph, items in grouped.items()}
