"""Feature names taken from the corrected cohort notebook.

The names are the column identifiers printed by CARE_TRACE_01_Cohort.ipynb.
This module does not open a participant table and does not assign a causal role.
"""

from __future__ import annotations

from dataclasses import dataclass

# Step 8 select list, with age renamed in the correction step.
_UTILIZATION = (
    ("prior_visits_365", "Count of visits in the 365 days before the index admission."),
    ("prior_inpatient_365", "Count of inpatient visits in the 365 days before the index admission."),
    ("prior_emergency_365", "Count of emergency visits in the 365 days before the index admission."),
    ("prior_outpatient_365", "Count of outpatient visits in the 365 days before the index admission."),
    ("days_since_last_visit", "Days from the last recorded visit to the index admission."),
    ("prior_conditions_365", "Count of condition records in the 365 days before the index admission."),
    ("prior_unique_conditions_365", "Count of distinct conditions in the 365 days before the index admission."),
    ("prior_drugs_365", "Count of drug exposures in the 365 days before the index admission."),
    ("prior_unique_drugs_365", "Count of distinct drugs in the 365 days before the index admission."),
    ("prior_procedures_365", "Count of procedures in the 365 days before the index admission."),
    ("prior_unique_procedures_365", "Count of distinct procedures in the 365 days before the index admission."),
    ("prior_measurements_365", "Count of measurements in the 365 days before the index admission."),
)

# COMORBIDITY_ROOTS in notebook step 9. Window is days -365 through -1.
_COMORBIDITY = (
    ("hx_diabetes", "Diabetes mellitus recorded before the index admission."),
    ("hx_hypertension", "Hypertensive disorder recorded before the index admission."),
    ("hx_copd", "Chronic obstructive lung disease recorded before the index admission."),
    ("hx_heart_failure", "Congestive heart failure recorded before the index admission."),
    ("hx_chronic_kidney_disease", "Chronic kidney disease recorded before the index admission."),
    ("hx_stroke", "Cerebrovascular accident recorded before the index admission."),
    ("hx_epilepsy", "Epilepsy recorded before the index admission."),
    ("hx_depression", "Depressive disorder recorded before the index admission."),
    ("hx_dementia", "Dementia recorded before the index admission."),
)

# SDOH_QUESTIONS in notebook step 10. Responses after admission are excluded there.
_SDOH = (
    ("sdoh_education", "Highest grade of school reported on a survey completed before the index admission."),
    ("sdoh_income", "Annual income reported on a survey completed before the index admission."),
    ("sdoh_employment", "Employment status reported on a survey completed before the index admission."),
    ("sdoh_insurance", "Health insurance reported on a survey completed before the index admission."),
    ("sdoh_marital_status", "Marital status reported on a survey completed before the index admission."),
)

# TV_FEATURES in the time-varying step. Counts exclude the current decision day.
_TIME_VARYING = (
    ("tv_prior3d_conditions", "Condition records during the three days before the current hospital day. The current day is not included."),
    ("tv_prior3d_drugs", "Drug exposures during the three days before the current hospital day. The current day is not included."),
    ("tv_prior3d_procedures", "Procedures during the three days before the current hospital day. Rehabilitation procedures are not included. The current day is not included."),
    ("tv_prior3d_measurements", "Measurements during the three days before the current hospital day. The current day is not included."),
    ("tv_prior3d_min_gcs", "Lowest Glasgow coma score total during the three days before the current hospital day."),
    ("tv_gcs_available", "Whether a Glasgow coma score total was recorded during the three days before the current hospital day."),
)


@dataclass(frozen=True)
class ClinicalFeature:
    feature_id: str
    display_name: str
    description: str
    timing: str
    group: str

    def clock_phrase(self) -> str:
        if self.timing == "baseline":
            return "recorded before the rehabilitation decision"
        if self.timing == "post_treatment":
            return "recorded after the rehabilitation decision"
        return "the chart does not state when this was recorded"


def _row(feature_id: str, description: str, timing: str, group: str) -> ClinicalFeature:
    display = feature_id.replace("_", " ")
    return ClinicalFeature(feature_id, display, description, timing, group)


def clinical_features() -> tuple[ClinicalFeature, ...]:
    rows = [
        _row("age_at_admission", "Age in years on the day of the index admission.", "baseline", "demographics"),
        _row("sex_at_birth", "Sex recorded at birth on the person table.", "baseline", "demographics"),
        _row("race", "Race recorded on the person table.", "baseline", "demographics"),
        _row("ethnicity", "Ethnicity recorded on the person table.", "baseline", "demographics"),
    ]
    rows.extend(_row(name, text, "baseline", "utilization") for name, text in _UTILIZATION)
    rows.extend(_row(name, text, "baseline", "comorbidity") for name, text in _COMORBIDITY)
    rows.extend(_row(name, text, "baseline", "socioeconomic") for name, text in _SDOH)
    rows.extend(_row(name, text, "post_treatment", "time_varying") for name, text in _TIME_VARYING)
    return tuple(rows)


def features_by_id() -> dict[str, ClinicalFeature]:
    return {feature.feature_id: feature for feature in clinical_features()}


def arm_a_features() -> tuple[str, ...]:
    """Notebook ARM_A_FEATURES. Demographics only."""
    return ("age_at_admission", "sex_at_birth", "race", "ethnicity")


def arm_b_features() -> tuple[str, ...]:
    """Notebook ARM_B_FEATURES. Strict pre-admission clinical columns."""
    return tuple(
        feature.feature_id
        for feature in clinical_features()
        if feature.group in {"demographics", "utilization", "comorbidity"}
    )


def arm_b_sdoh_features() -> tuple[str, ...]:
    return arm_b_features() + tuple(
        feature.feature_id for feature in clinical_features() if feature.group == "socioeconomic"
    )


def time_varying_features() -> tuple[str, ...]:
    return tuple(feature.feature_id for feature in clinical_features() if feature.group == "time_varying")
