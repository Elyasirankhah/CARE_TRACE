"""Final read of the frozen Milestone 5 files.

Writes outputs/milestone5_final_analysis.json. Does not rewrite the frozen
CPU file, the language-model file, the decision cache, or the development
diagnostics. Pretreatment-restricted LASSO and the single-variable ablations
are new fits on the same seeds. They are not a new language-model run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from care_trace.evidence.development_audit import COMPLETED
from care_trace.evidence.heldout_estimation import _fit_arm
from care_trace.evidence.revised_cases import development_cases, heldout_cases, should_adjust
from care_trace.evidence.revised_simulation import INDEPENDENT_GRAPHS, draw_graph

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
FROZEN = (
    "milestone5_heldout_cpu.json",
    "milestone5_heldout_llm.json",
    "milestone5_heldout_decisions.json",
    "milestone5_development_audit.json",
)
REFERENCES = (
    "full_pretreatment",
    "prediction",
    "prediction_pretreatment",
    "lasso",
    "double_lasso",
    "lasso_pretreatment",
    "double_lasso_pretreatment",
    "oracle_minimal",
    "oracle_efficient",
)
GROUNDED = (
    "bm25",
    "qwen_embedding",
    "oracle_passages",
    "irrelevant",
    "shuffled",
    "incorrect",
    "insufficient",
    "conflicting",
)
LARGE_BIAS = 0.10
MODELS = ("gpt-oss-120b", "qwen3-235b-awq")


def _round(value, digits=4):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return round(float(value), digits)


def _metrics(rows: list[dict]) -> dict:
    estimate = np.asarray([row["estimate"] for row in rows], dtype=float)
    truth = np.asarray([row["truth"] for row in rows], dtype=float)
    error = estimate - truth
    return {
        "n_seeds": len(rows),
        "bias": _round(error.mean()),
        "bias_se": _round(error.std(ddof=1) / np.sqrt(len(error))),
        "mae": _round(np.mean(np.abs(error))),
        "rmse": _round(np.sqrt(np.mean(error**2))),
        "coverage": _round(np.mean([row["covered"] for row in rows])),
        "mean_width": _round(np.mean([row["width"] for row in rows])),
        "mean_ess_treated": _round(np.mean([row["ess_treated"] for row in rows]), 1),
        "mean_ess_control": _round(np.mean([row["ess_control"] for row in rows]), 1),
        "mean_confounder_recall": _round(np.mean([row["confounder_recall"] for row in rows])),
        "mean_collider_inclusion": _round(np.mean([row["collider_inclusion"] for row in rows])),
        "mean_instrument_inclusion": _round(np.mean([row["instrument_inclusion"] for row in rows])),
        "mean_adjustment_precision": _round(np.mean([row["adjustment_precision"] for row in rows])),
        "mean_adjustment_recall": _round(np.mean([row["adjustment_recall"] for row in rows])),
    }


def _paired(left: list[dict], right: list[dict]) -> dict | None:
    by_seed_left = {row["seed"]: row for row in left}
    by_seed_right = {row["seed"]: row for row in right}
    seeds = sorted(set(by_seed_left) & set(by_seed_right))
    if len(seeds) < 2:
        return None
    gaps = np.asarray(
        [by_seed_left[seed]["abs_error"] - by_seed_right[seed]["abs_error"] for seed in seeds],
        dtype=float,
    )
    mean = float(gaps.mean())
    se = float(gaps.std(ddof=1) / np.sqrt(len(gaps)))
    return {
        "mae_gap": _round(mean),
        "mae_gap_se": _round(se),
        "interval_low": _round(mean - 1.96 * se),
        "interval_high": _round(mean + 1.96 * se),
        "n_seeds": len(seeds),
        "excludes_zero": bool(mean - 1.96 * se > 0 or mean + 1.96 * se < 0),
    }


def _index(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        grouped[(row["graph"], int(row["n"]), row["arm"], row["estimator"])].append(row)
    return grouped


def _pretreatment_pool(draw) -> list[str]:
    return [name for name, factor in draw.factors.items() if factor.timing == "baseline"]


def _ablation_sets(draw) -> dict[str, list[str]]:
    demo = ["age", "sex"]
    conf, pred, inst, coll, med, irr, echo = [], [], [], [], [], [], []
    for name, factor in draw.factors.items():
        if name in {"age", "sex"}:
            continue
        if factor.role == "confounder":
            conf.append(name)
        elif factor.role == "outcome_predictor":
            pred.append(name)
        elif factor.role == "instrument":
            inst.append(name)
        elif factor.role == "collider":
            coll.append(name)
        elif factor.role == "mediator":
            med.append(name)
        elif factor.role == "post_treatment_copy":
            echo.append(name)
        elif factor.role == "irrelevant":
            irr.append(name)
    efficient = demo + conf + pred
    sets = {
        "efficient_plus_demographics": efficient,
        "miss_confounder": demo + pred,
        "miss_predictor": demo + conf,
        "plus_instrument": efficient + inst,
        "plus_collider": efficient + coll,
        "plus_irrelevant": efficient + irr,
        "instrument_only": demo + inst,
        "collider_only": demo + coll,
        "demographics_only": demo,
    }
    if med:
        sets["plus_mediator"] = efficient + med
    if echo:
        sets["plus_echo"] = efficient + echo
        sets["echo_only"] = demo + echo
    return sets


def _fit_new(graphs, sizes, seeds) -> list[dict]:
    rows = []
    for graph in graphs:
        for n in sizes:
            print(f"refit {graph} n={n}", flush=True)
            for seed in seeds:
                draw = draw_graph(graph, n, seed)
                pool = _pretreatment_pool(draw)
                rows.extend(_fit_arm(draw, "lasso_pretreatment", pool, 5, seed, 0.001, "lasso"))
                rows.extend(_fit_arm(draw, "double_lasso_pretreatment", pool, 5, seed, 0.001, "double_lasso"))
                if n == 5000:
                    for name, columns in _ablation_sets(draw).items():
                        rows.extend(_fit_arm(draw, f"ablate_{name}", columns, 5, seed, 0.001, None))
    return rows


def _selection_rates(rows: list[dict]) -> dict:
    report = {}
    for row in rows:
        if row.get("estimator") != "aipw" or row.get("status") != "ok":
            continue
        key = f"{row['graph']}|{row['n']}|{row['arm']}"
        bucket = report.setdefault(key, {"n": 0, "counts": {}})
        bucket["n"] += 1
        for name in row.get("selected") or []:
            bucket["counts"][name] = bucket["counts"].get(name, 0) + 1
    compact = {}
    for key, bucket in report.items():
        compact[key] = {
            name: _round(count / bucket["n"], 3)
            for name, count in sorted(bucket["counts"].items())
        }
    return compact


def _decision_class(record: dict) -> str:
    if record.get("truncated") or not record.get("json_valid"):
        return "unresolved"
    role = record.get("generated_role")
    if role in {None, "", "unknown"} or record.get("final_adjustment") == "abstain":
        return "unresolved"
    arm = record.get("arm")
    citation = record.get("citation_status")
    if arm != "no_retrieval" and citation not in {None, "supported"}:
        return "unresolved"
    if record.get("final_adjustment") == "adjust":
        return "include"
    return "exclude"


def _role_counts(records: list[dict], cases) -> dict:
    by_id = {case.case_id: case for case in cases}
    buckets = {"include": [], "exclude": [], "unresolved": []}
    for record in records:
        buckets[_decision_class(record)].append(by_id[record["case_id"]])
    def tally(chosen):
        roles = defaultdict(int)
        for case in chosen:
            roles[f"{case.known_timing}:{case.true_role}"] += 1
        return dict(roles)
    missed_confounders = [
        case.case_id
        for case in by_id.values()
        if case.true_role == "confounder" and case.known_timing == "baseline" and case not in buckets["include"]
    ]
    return {
        "n_include": len(buckets["include"]),
        "n_exclude": len(buckets["exclude"]),
        "n_unresolved": len(buckets["unresolved"]),
        "include_roles": tally(buckets["include"]),
        "unresolved_roles": tally(buckets["unresolved"]),
        "exclude_roles": tally(buckets["exclude"]),
        "confounders_not_included": missed_confounders,
        "trigger_any_unresolved_baseline": any(case.known_timing == "baseline" for case in buckets["unresolved"]),
    }


def _development_policy() -> list[dict]:
    cases = development_cases()
    rows = []
    for spec in COMPLETED:
        payload = json.loads((OUTPUTS / spec["file"]).read_text(encoding="utf-8"))
        grouped = defaultdict(list)
        for record in payload["records"]:
            grouped[record["arm"]].append(record)
        for arm, records in sorted(grouped.items()):
            summary = _role_counts(records, cases)
            summary["model"] = spec["name"]
            summary["arm"] = arm
            summary["scope"] = "development_cases_only"
            rows.append(summary)
    return rows


def _heldout_failures(decisions: dict) -> list[dict]:
    cases = {case.case_id: case for case in heldout_cases()}
    rows = []
    for record in decisions["records"]:
        case = cases[record["case_id"]]
        label = _decision_class(record)
        rows.append(
            {
                "model": record["model"],
                "arm": record["arm"],
                "case_id": case.case_id,
                "true_role": case.true_role,
                "known_timing": case.known_timing,
                "should_adjust": should_adjust(case),
                "decision": label,
                "final_adjustment": record.get("final_adjustment"),
                "generated_role": record.get("generated_role"),
                "truncated": bool(record.get("truncated")),
                "json_valid": bool(record.get("json_valid")),
                "rejection": record.get("rejection") or "",
                "primary_role_correct": (
                    not record.get("truncated")
                    and record.get("json_valid")
                    and record.get("generated_role") == case.true_role
                ),
            }
        )
    return rows


def _graph_for_case(case_id: str) -> str:
    number = int(case_id[1:])
    if 1 <= number <= 6:
        return "arrival_clock"
    if 7 <= number <= 10:
        return "face_sheet_clock"
    raise KeyError(case_id)


def _set_mistakes(failures: list[dict]) -> list[dict]:
    """One row per model, evidence arm, and graph. Age and sex are ignored."""
    grouped = defaultdict(list)
    for row in failures:
        if row["case_id"] == "post_decision_echo":
            continue
        grouped[(row["model"], row["arm"], _graph_for_case(row["case_id"]))].append(row)
    report = []
    for (model, arm, graph), rows in sorted(grouped.items()):
        included = {row["case_id"] for row in rows if row["decision"] == "include"}
        unresolved = [row for row in rows if row["decision"] == "unresolved"]
        missing_confounder = [
            row["case_id"] for row in rows if row["true_role"] == "confounder" and row["case_id"] not in included
        ]
        missing_predictor = [
            row["case_id"] for row in rows if row["true_role"] == "outcome_predictor" and row["case_id"] not in included
        ]
        included_instrument = [row["case_id"] for row in rows if row["true_role"] == "instrument" and row["case_id"] in included]
        included_collider = [row["case_id"] for row in rows if row["true_role"] == "collider" and row["case_id"] in included]
        included_mediator = [row["case_id"] for row in rows if row["true_role"] == "mediator" and row["case_id"] in included]
        included_irrelevant = [row["case_id"] for row in rows if row["true_role"] == "irrelevant" and row["case_id"] in included]
        harmful = missing_confounder + included_collider + included_instrument + included_mediator
        report.append(
            {
                "model": model,
                "arm": arm,
                "graph": graph,
                "included": sorted(included),
                "missing_confounder": missing_confounder,
                "missing_predictor": missing_predictor,
                "included_instrument": included_instrument,
                "included_collider": included_collider,
                "included_mediator": included_mediator,
                "included_irrelevant": included_irrelevant,
                "unresolved": [
                    {"case_id": row["case_id"], "true_role": row["true_role"], "rejection": row["rejection"]}
                    for row in unresolved
                ],
                "n_unresolved": len(unresolved),
                "n_truncated": sum(row["truncated"] for row in rows),
                "primary_role_accuracy": _round(np.mean([row["primary_role_correct"] for row in rows])),
                "n_structural_mistakes": len(missing_confounder) + len(missing_predictor) + len(included_instrument)
                + len(included_collider) + len(included_mediator) + len(included_irrelevant),
                "single_harmful_deviation": len(harmful) == 1 and not missing_predictor and not included_irrelevant,
            }
        )
    return report


def _variation(index, arm: str, estimator: str) -> dict:
    report = {}
    for n in (500, 1000, 5000):
        within = {}
        centers = []
        for graph in INDEPENDENT_GRAPHS:
            rows = index.get((graph, n, arm, estimator), [])
            if len(rows) < 2:
                continue
            values = np.asarray([row["estimate"] for row in rows], dtype=float)
            within[graph] = {"mc_mean": _round(values.mean()), "mc_sd": _round(values.std(ddof=1))}
            centers.append(float(values.mean()))
        leak = index.get(("arrival_leak", n, arm, estimator), [])
        arrival = index.get(("arrival_clock", n, arm, estimator), [])
        correlation = None
        if leak and arrival:
            paired_seeds = sorted(set(row["seed"] for row in leak) & set(row["seed"] for row in arrival))
            if len(paired_seeds) > 2:
                left = {row["seed"]: row["estimate"] for row in arrival}
                right = {row["seed"]: row["estimate"] for row in leak}
                a = np.asarray([left[seed] for seed in paired_seeds])
                b = np.asarray([right[seed] for seed in paired_seeds])
                if a.std() > 0 and b.std() > 0:
                    correlation = _round(np.corrcoef(a, b)[0, 1])
        between = float(np.std(centers, ddof=1)) if len(centers) > 1 else float("nan")
        report[str(n)] = {
            "within_graph": within,
            "between_two_independent_graphs_sd": _round(between),
            "n_independent_graphs": len(centers),
            "arrival_clock_vs_arrival_leak_estimate_correlation": correlation,
        }
    return report


def main() -> None:
    frozen_bytes = {name: (OUTPUTS / name).stat().st_size for name in FROZEN}
    llm = json.loads((OUTPUTS / "milestone5_heldout_llm.json").read_text(encoding="utf-8"))
    cpu = json.loads((OUTPUTS / "milestone5_heldout_cpu.json").read_text(encoding="utf-8"))
    decisions = json.loads((OUTPUTS / "milestone5_heldout_decisions.json").read_text(encoding="utf-8"))
    index = _index(llm["rows"])
    cpu_index = _index(cpu["rows"])
    check_key = ("arrival_clock", 5000, "oracle_efficient", "aipw")
    llm_bias = _metrics(index[check_key])["bias"]
    cpu_bias = _metrics(cpu_index[check_key])["bias"]
    graphs = ["arrival_clock", "face_sheet_clock", "arrival_leak"]
    sizes = [500, 1000, 5000]
    new_rows = _fit_new(graphs, sizes, list(range(30)))
    for key, rows in _index(new_rows).items():
        index[key] = rows
    arms = sorted({key[2] for key in index})
    metrics = []
    for graph in graphs:
        for n in sizes:
            for arm in arms:
                for estimator in ("aipw", "ipw"):
                    rows = index.get((graph, n, arm, estimator), [])
                    if not rows:
                        continue
                    metrics.append({"graph": graph, "n": n, "arm": arm, "estimator": estimator, **_metrics(rows)})
    contrasts = []
    llm_arms = [arm for arm in arms if arm.startswith(MODELS)]
    for graph in graphs:
        for n in sizes:
            for estimator in ("aipw", "ipw"):
                for arm in llm_arms:
                    left = index.get((graph, n, arm, estimator), [])
                    for reference in REFERENCES:
                        right = index.get((graph, n, reference, estimator), [])
                        gap = _paired(left, right)
                        if gap is None:
                            continue
                        contrasts.append(
                            {
                                "graph": graph,
                                "n": n,
                                "estimator": estimator,
                                "arm": arm,
                                "reference": reference,
                                **gap,
                            }
                        )
    grounding = []
    for graph in graphs:
        for n in sizes:
            for estimator in ("aipw", "ipw"):
                for model in MODELS:
                    base = index.get((graph, n, f"{model}__no_retrieval", estimator), [])
                    for arm in GROUNDED:
                        left = index.get((graph, n, f"{model}__{arm}", estimator), [])
                        gap = _paired(left, base)
                        if gap is None:
                            continue
                        grounding.append(
                            {
                                "graph": graph,
                                "n": n,
                                "estimator": estimator,
                                "model": model,
                                "arm": arm,
                                "baseline": "no_retrieval",
                                **gap,
                            }
                        )
    failures = _heldout_failures(decisions)
    mistakes = _set_mistakes(failures)
    by_metric = {(row["graph"], row["n"], row["arm"], row["estimator"]): row for row in metrics}
    attribution = []
    for mistake in mistakes:
        arm = f"{mistake['model']}__{mistake['arm']}"
        metric = by_metric.get((mistake["graph"], 5000, arm, "aipw"))
        if metric is None:
            continue
        large = abs(metric["bias"]) > LARGE_BIAS
        sufficient = []
        if large and mistake["missing_confounder"]:
            sufficient.append("missing_confounder")
        if large and mistake["included_mediator"]:
            sufficient.append("included_mediator")
        attribution.append(
            {
                **mistake,
                "aipw_bias_n5000": metric["bias"],
                "aipw_rmse_n5000": metric["rmse"],
                "aipw_coverage_n5000": metric["coverage"],
                "large_error": large,
                "single_variable_sufficient_for_large_error": large and len(sufficient) == 1 and mistake["n_structural_mistakes"] <= 2,
                "sufficient_modes": sufficient,
            }
        )
    payload = {
        "protocol": "revised-heldout-v1-final-analysis",
        "frozen_files_bytes_before": frozen_bytes,
        "cpu_and_llm_efficient_oracle_bias_match": llm_bias == cpu_bias,
        "cpu_efficient_oracle_bias": cpu_bias,
        "llm_file_efficient_oracle_bias": llm_bias,
        "large_bias_threshold": LARGE_BIAS,
        "target_ate": 1.0,
        "notes": [
            "Ten held-out records are variables, not ten graphs.",
            "Independent structural worlds are arrival_clock and face_sheet_clock.",
            "arrival_leak repeats the arrival_clock equations and adds post_decision_echo.",
            "Pretreatment LASSO and ablations use the same seeds and were not in the frozen files.",
            "No language-model weights were loaded.",
            "Models are not ranked by treatment-effect error.",
        ],
        "metrics": metrics,
        "paired_against_references": contrasts,
        "grounding_minus_no_retrieval": grounding,
        "selection_rates_new_arms": _selection_rates(new_rows),
        "heldout_case_decisions": failures,
        "adjustment_mistakes": mistakes,
        "large_error_attribution": attribution,
        "variation": {
            arm: _variation(index, arm, "aipw")
            for arm in (
                "oracle_efficient",
                "oracle_minimal",
                "full_pretreatment",
                "double_lasso_pretreatment",
                "lasso_pretreatment",
                "gpt-oss-120b__oracle_passages",
                "gpt-oss-120b__no_retrieval",
                "qwen3-235b-awq__oracle_passages",
                "qwen3-235b-awq__bm25",
                "qwen3-235b-awq__qwen_embedding",
            )
        },
        "development_policy_counts": _development_policy(),
    }
    destination = OUTPUTS / "milestone5_final_analysis.json"
    destination.write_text(json.dumps(payload), encoding="utf-8")
    after = {name: (OUTPUTS / name).stat().st_size for name in FROZEN}
    if after != frozen_bytes:
        raise SystemExit(f"frozen files changed: {after}")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
