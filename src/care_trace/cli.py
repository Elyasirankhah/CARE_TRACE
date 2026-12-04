"""Command line for the synthetic audit. No participant file is read."""

from __future__ import annotations

import argparse

import numpy as np

from care_trace import __version__
from care_trace.aipw import cross_fit_aipw
from care_trace.audit import bm25_hits, covariate_report, embedding_hits, label_decision
from care_trace.designs import confounding_clinical
from care_trace.evidence.corpus import synthetic_passage
from care_trace.evidence.retrieve import hashing_embed


def run_demo() -> str:
    """Synthetic passages, one labeling decision, and one known-effect fit."""
    age = synthetic_passage(
        "age:relevant",
        "age",
        "Age recorded before treatment predicts both rehabilitation and the outcome.",
        "caretrace-demo",
    )
    lab = synthetic_passage(
        "lab:after",
        "lab",
        "The laboratory value was recorded after rehabilitation had started.",
        "caretrace-demo",
    )
    passages = [age, lab]
    hits = bm25_hits(passages, "age before treatment", k=3, bonus=False)
    shown = {hit.passage_id for hit in hits}
    age_label = label_decision(
        {
            "truncated": False,
            "json_valid": True,
            "generated_role": "confounder",
            "final_adjustment": "adjust",
            "generated_citations": ["age:relevant"],
            "known_timing": "baseline",
        },
        shown,
        arm="bm25",
    )
    missing_citation = label_decision(
        {
            "truncated": False,
            "json_valid": True,
            "generated_role": "confounder",
            "final_adjustment": "adjust",
            "generated_citations": ["not-shown"],
            "known_timing": "baseline",
        },
        shown,
        arm="bm25",
    )
    report = covariate_report(
        {"age": age_label, "lab": "include"},
        {"age": "baseline", "lab": "post_treatment"},
    )
    vectors = hashing_embed([age.text, lab.text])
    nearest = embedding_hits(vectors[0], vectors, [age.passage_id, lab.passage_id], k=1)
    draw = confounding_clinical(n=400, seed=3)
    features = np.hstack([draw.demographic, draw.extra])
    fit = cross_fit_aipw(features, draw.treatment, draw.outcome, n_splits=4, seed=0)
    lines = [
        "CARE-TRACE synthetic audit",
        f"BM25 shown: {', '.join(hit.passage_id for hit in hits)}",
        f"Cited age record: {age_label}",
        f"Citation outside the shown set: {missing_citation}",
        f"Baseline selected: {', '.join(report['selected']) or 'none'}",
        f"Removed by timing: {', '.join(report['excluded_by_chart_clock']) or 'none'}",
        f"Nearest embedding passage: {nearest[0][0]}",
        f"Known effect {draw.ate:.1f}; cross-fit estimate {fit.estimate:.3f}",
        "An include list is not a validated adjustment set.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="caretrace",
        description="Audit covariate decisions on synthetic data. This does not certify an adjustment set.",
    )
    parser.add_argument("--version", action="version", version=f"caretrace {__version__}")
    parser.add_argument("command", nargs="?", default="demo", choices=("demo",))
    parser.parse_args(argv)
    print(run_demo())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
