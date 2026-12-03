"""Clinical application checks. No network and no participant rows."""

from care_trace.clinical.features import arm_a_features, arm_b_features, arm_b_sdoh_features, clinical_features
import numpy as np

from care_trace.clinical.prepare import (
    adjustment_from_labels,
    analysis_plan,
    baseline_decision_set,
    clinical_label,
    passages_from_records,
    prompt_manifest,
    rank_bm25,
    sets_from_raw,
)
from care_trace.clinical.selection import select_names
from care_trace.clinical.pubmed import parse_pubmed_xml
from care_trace.evidence.revised_cases import FORBIDDEN_TOKENS
from care_trace.run_clinical import refuse_participant_access

_XML = """
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345678</PMID>
      <Article>
        <ArticleTitle>Early rehabilitation after traumatic brain injury</ArticleTitle>
        <Abstract>
          <AbstractText Label="Background">Adults hospitalized with traumatic brain injury.</AbstractText>
          <AbstractText>Readmission within 30 days was recorded.</AbstractText>
        </Abstract>
        <Journal><Title>Example Journal</Title></Journal>
        <Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_notebook_feature_counts_match_the_corrected_summary():
    features = clinical_features()
    assert len(features) == 36
    assert len(arm_a_features()) == 4
    assert len(arm_b_features()) == 25
    assert len(arm_b_sdoh_features()) == 30
    assert "hx_diabetes" in arm_b_features()
    assert "sdoh_income" in arm_b_sdoh_features()
    assert "tv_prior3d_min_gcs" in {feature.feature_id for feature in features}
    assert "person_id" not in {feature.feature_id for feature in features}


def test_feature_text_hides_role_names():
    blob = "\n".join(feature.description for feature in clinical_features()).lower()
    for token in FORBIDDEN_TOKENS:
        assert token not in blob


def test_pubmed_parser_keeps_only_a_numeric_pmid():
    rows = parse_pubmed_xml(_XML)
    assert rows[0]["pmid"] == "12345678"
    assert "Readmission within 30 days" in rows[0]["abstract"]
    assert rows[0]["year"] == "2020"


def test_passages_require_a_real_pmid_and_an_abstract():
    rows = passages_from_records(
        [
            {"pmid": "12345678", "title": "Title", "year": "2020", "abstract": "A real abstract.", "provenance": "PubMed PMID 12345678"},
            {"pmid": "not-a-pmid", "abstract": "skip"},
            {"pmid": "222", "abstract": ""},
        ]
    )
    assert [row.source_id for row in rows] == ["pmid:12345678"]


def test_bm25_ranks_the_stored_abstract():
    passages = passages_from_records(
        [{"pmid": "12345678", "title": "Early rehabilitation", "year": "2020", "abstract": "Thirty day readmission after traumatic brain injury.", "provenance": "PubMed PMID 12345678"}]
    )
    ranked = rank_bm25(clinical_features(), passages, k=1)
    assert ranked["age_at_admission"] == ["pmid12345678"]


def test_automatic_set_is_not_validated():
    shown = {"pmid12345678"}
    label = clinical_label(
        {
            "json_valid": True,
            "truncated": False,
            "generated_role": "confounder",
            "generated_citations": ["pmid12345678"],
            "known_timing": "baseline",
            "final_adjustment": "adjust",
        },
        shown,
    )
    assert label == "include"
    result = adjustment_from_labels({"age_at_admission": label, "tv_prior3d_min_gcs": "unresolved"})
    assert result["validated_causal_estimate"] is False
    assert result["incomplete"] is True
    assert result["human_review_required"] is False


def test_plan_keeps_the_longitudinal_estimand_and_does_not_read_rows():
    plan = analysis_plan({"bm25": {}, "qwen_embedding": {}})
    assert plan["estimand"]["design"] == "longitudinal_incremental_propensity"
    assert plan["estimand"]["primary_contrast"].startswith("Thirty-day risk under delta 2")
    assert plan["estimand"]["same_estimand_across_methods"] is True
    assert plan["estimators"]["static_aipw_substituted"] is False
    assert plan["participant_rows_read"] is False
    assert plan["validated_causal_estimate"] is False
    assert plan["primary_model"] == "gpt-oss-120b"
    assert plan["cate_gate"]["estimated_here"] is False
    baseline = set(plan["conventional_adjustment_sets"]["full_clinical"])
    assert set(plan["time_varying_feature_ids"]).isdisjoint(baseline)


def test_no_retrieval_can_include_without_a_citation():
    label = clinical_label(
        {
            "json_valid": True,
            "truncated": False,
            "generated_role": "confounder",
            "generated_citations": [],
            "known_timing": "baseline",
            "final_adjustment": "adjust",
        },
        set(),
        arm="no_retrieval",
    )
    assert label == "include"


def test_lagged_columns_stay_out_of_the_baseline_set():
    result = baseline_decision_set(
        {"age_at_admission": "include", "tv_prior3d_min_gcs": "include", "hx_diabetes": "unresolved"}
    )
    assert result["selected"] == ["age_at_admission"]
    assert result["excluded_by_chart_clock"] == ["tv_prior3d_min_gcs"]
    assert result["unresolved"] == ["hx_diabetes"]
    assert result["validated_causal_estimate"] is False


def test_stored_response_keeps_the_raw_text_and_the_pmid():
    raw = '{"role":"confounder","timing":"baseline","adjustment":"adjust","passage_ids":["pmid12345678"],"reasoning":"cited"}'
    labeled = sets_from_raw(
        [
            {
                "model": "gpt-oss-120b",
                "arm": "bm25",
                "feature_id": "age_at_admission",
                "shown_passage_ids": ["pmid12345678"],
                "raw_text": raw,
                "truncated": False,
            }
        ]
    )
    assert labeled["records"][0]["raw_text"] == raw
    assert labeled["records"][0]["shown_passage_ids"] == ["pmid12345678"]
    assert labeled["sets"]["care_trace_gpt_oss_120b_bm25"]["selected"] == ["age_at_admission"]
    assert labeled["validated_causal_estimate"] is False


def test_prompt_manifest_includes_the_unaided_arm():
    passages = passages_from_records(
        [{"pmid": "12345678", "title": "Early rehabilitation", "year": "2020", "abstract": "Thirty day readmission after traumatic brain injury.", "provenance": "PubMed PMID 12345678"}]
    )
    ranked = rank_bm25(clinical_features(), passages, k=1)
    manifest = prompt_manifest(passages, {"bm25": ranked, "qwen_embedding": {}})
    arms = {row["arm"] for row in manifest["prompts"]}
    assert "no_retrieval" in arms
    assert "bm25" in arms
    assert "qwen_embedding" not in arms


def test_lasso_rejects_a_lagged_column():
    try:
        select_names(np.ones((4, 1)), np.array([0, 1, 0, 1]), ["tv_prior3d_min_gcs"], "treatment")
    except ValueError as exc:
        assert "Lagged" in str(exc)
    else:
        raise AssertionError("a lagged column should be rejected")


def test_participant_path_is_refused():
    try:
        refuse_participant_access("df_aug.parquet")
    except RuntimeError as exc:
        assert "authorized environment" in str(exc)
    else:
        raise AssertionError("participant access should be refused")
