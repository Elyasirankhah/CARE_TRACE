"""Milestone 6 CPU benchmark.

Fits the pretreatment statistical arms and the four scripted policies on the
six new equation families. Language-model decisions are added only from a
cache. This module does not load a model, does not read All of Us data, and
does not write a Milestone 4 or Milestone 5 result file.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from care_trace.evidence.heldout_estimation import _fit_arm
from care_trace.evidence.milestone6_policy import POLICIES, SCRIPTED_PATTERNS, apply_policy, reliability_label, scripted_labels
from care_trace.evidence.milestone6_simulation import FAMILIES, FROZEN_SPEC, TARGET_ATE, draw_family, pretreatment_names
from care_trace.evidence.revised_simulation import names_for

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = {
    "milestone4_results.json",
    "milestone4_extended_results.json",
    "milestone4_frozen_cpu.json",
    "milestone4_qwen_extended_results.json",
    "milestone4_qwen_smoke.json",
    "milestone4_diagnostic_qwen_results.json",
    "milestone4_diagnostic_llama_results.json",
    "milestone4_diagnostic_gpt_results.json",
    "milestone4_diagnostic_qwen3_32b_results.json",
    "milestone4_diagnostic_deepseek_r1_results.json",
    "milestone4_diagnostic_qwen235_awq_results.json",
    "milestone4_diagnostic_qwen235_awq_smoke.json",
    "milestone5_development_audit.json",
    "milestone5_heldout_cpu.json",
    "milestone5_heldout_llm.json",
    "milestone5_heldout_decisions.json",
    "milestone5_final_analysis.json",
    "milestone5_heldout_prompt_manifest.json",
}


def run(config: dict) -> dict:
    if config.get("read_all_of_us"):
        raise RuntimeError("All of Us files are not part of this benchmark")
    rows = []
    cate_rows = []
    cate_vectors = {}
    seeds = list(range(int(config["seed_count"])))
    cache_path = config.get("decision_cache")
    decisions = _load_decisions(cache_path) if cache_path else []
    jobs = [
        (
            graph,
            int(n),
            int(seed),
            int(config["n_splits"]),
            float(config["clip"]),
            bool(config.get("scripted_probes", True)),
            decisions,
        )
        for graph in config.get("graphs", FAMILIES)
        for n in config["sample_sizes"]
        for seed in seeds
    ]
    workers = int(config.get("workers") or 1)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, batch in enumerate(pool.map(_one_draw, jobs), start=1):
                if index % 30 == 0 or index == len(jobs):
                    print(f"draws {index}/{len(jobs)}", flush=True)
                _collect(batch, rows, cate_rows, cate_vectors)
    else:
        for index, job in enumerate(jobs, start=1):
            if index % 30 == 0 or index == 1:
                print(f"{job[0]} n={job[1]} seed={job[2]}", flush=True)
            _collect(_one_draw(job), rows, cate_rows, cate_vectors)
    payload = {
        "protocol": "milestone6-reliability-v1",
        "target_population_ate_when_constant": TARGET_ATE,
        "families": list(config.get("graphs", FAMILIES)),
        "independent_family_count": len(config.get("graphs", FAMILIES)),
        "sample_sizes": config["sample_sizes"],
        "seed_count": config["seed_count"],
        "n_splits": config["n_splits"],
        "clip": config["clip"],
        "frozen_spec": FROZEN_SPEC,
        "scripted_probes_are_not_model_outputs": True,
        "language_model_decisions": "cached" if decisions else "pending_one_b200",
        "cate_analysis_performed": False,
        "prompts_were_not_edited": True,
        "model_ranking_by_ate": False,
        "coefficients_were_not_revised_after_fitting": True,
        "cate_summaries": cate_rows,
        "summaries": summarize(rows),
        "paired": paired(rows),
        "variation": variation(rows),
        "rows": rows,
    }
    if cate_vectors and config.get("write_cate", True):
        destination = ROOT / "outputs" / config.get("cate_output", "milestone6_cate.npz")
        np.savez_compressed(destination, **cate_vectors)
        payload["cate_file"] = destination.name
    return payload


def _one_draw(job: tuple) -> tuple[list[dict], dict | None, tuple[str, np.ndarray] | None]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    graph, n, seed, n_splits, clip, probes, decisions = job
    family = draw_family(graph, n, seed)
    draw = family.draw
    fitted: dict[tuple, list] = {}
    rows = _statistical(draw, fitted, n_splits, seed, clip)
    if probes:
        rows.extend(_probes(draw, fitted, n_splits, seed, clip))
    if decisions:
        rows.extend(_cached_policies(draw, decisions, fitted, n_splits, seed, clip))
    summary = _cate_summary(family) if family.cate_varies else None
    vector = (f"{graph}_n{n}_s{seed}", family.individual_effects) if family.cate_varies else None
    return rows, summary, vector


def _collect(batch, rows, cate_rows, cate_vectors) -> None:
    drawn, summary, vector = batch
    rows.extend(drawn)
    if summary is not None:
        cate_rows.append(summary)
    if vector is not None:
        cate_vectors[vector[0]] = vector[1]


def _load_decisions(path: str) -> list[dict]:
    file = Path(path)
    if not file.is_file():
        file = ROOT / path
    if not file.is_file():
        raise FileNotFoundError(f"Missing decision cache {path}")
    payload = json.loads(file.read_text(encoding="utf-8"))
    return payload["records"]


def _statistical(draw, fitted, n_splits, seed, clip) -> list[dict]:
    specs = (
        ("demographics", names_for(draw, "demographics"), None),
        ("full_pretreatment", names_for(draw, "full_pretreatment"), None),
        ("prediction_pretreatment", pretreatment_names(draw), "prediction_pretreatment"),
        ("lasso_pretreatment", pretreatment_names(draw), "lasso"),
        ("double_lasso_pretreatment", pretreatment_names(draw), "double_lasso"),
        ("oracle_minimal", names_for(draw, "oracle_minimal"), None),
        ("oracle_efficient", names_for(draw, "oracle_efficient"), None),
    )
    rows = []
    for arm, names, select in specs:
        rows.extend(_rows_for(draw, fitted, arm, names, select, n_splits, seed, clip, _statistical_meta()))
    return rows


def _probes(draw, fitted, n_splits, seed, clip) -> list[dict]:
    rows = []
    for pattern in SCRIPTED_PATTERNS:
        labels = scripted_labels(draw.graph, pattern)
        for policy in POLICIES:
            names, meta = apply_policy(draw, labels, policy)
            meta = {**meta, "probe": pattern, "source": "scripted_probe"}
            arm = f"probe_{pattern}__{policy}"
            rows.extend(_rows_for(draw, fitted, arm, names, None, n_splits, seed, clip, meta))
    return rows


def _cached_policies(draw, records, fitted, n_splits, seed, clip) -> list[dict]:
    members = {name for name in draw.factors if name not in {"age", "sex"}}
    grouped: dict[tuple, dict[str, str]] = defaultdict(dict)
    origins: dict[tuple, str] = {}
    for record in records:
        if record["case_id"] not in members:
            continue
        key = (record["model"], record["arm"])
        grouped[key][record["case_id"]] = reliability_label(record)
        origins[key] = "language_model_cache"
    rows = []
    for (model, evidence), labels in grouped.items():
        if set(labels) != members:
            continue
        for policy in POLICIES:
            names, meta = apply_policy(draw, labels, policy)
            meta = {**meta, "probe": evidence, "source": origins[(model, evidence)], "model": model}
            arm = f"{model}__{evidence}__{policy}"
            rows.extend(_rows_for(draw, fitted, arm, names, None, n_splits, seed, clip, meta))
    return rows


def _rows_for(draw, fitted, arm, names, select, n_splits, seed, clip, meta) -> list[dict]:
    key = (tuple(names), select or "")
    if key not in fitted:
        fitted[key] = _fit_arm(draw, arm, list(names), n_splits, seed, clip, select)
    copied = []
    for row in fitted[key]:
        item = dict(row)
        item["arm"] = arm
        item["selected"] = list(row.get("selected") or [])
        item["outcome_predictor_recall"] = _predictor_recall(item["selected"], draw)
        item.update(_public_meta(meta))
        copied.append(item)
    return copied


def _statistical_meta() -> dict:
    return {
        "policy": "statistical",
        "incomplete": False,
        "validated_causal_estimate": True,
        "fell_back_to_full_pretreatment": False,
        "n_unresolved": 0,
        "n_unresolved_baseline": 0,
        "n_clinical": 0,
        "unresolved_rate": 0.0,
        "unresolved_ids": [],
        "probe": "",
        "source": "statistical",
        "model": "",
    }


def _public_meta(meta: dict) -> dict:
    return {
        "policy": meta["policy"],
        "incomplete": bool(meta["incomplete"]),
        "validated_causal_estimate": bool(meta["validated_causal_estimate"]),
        "fell_back_to_full_pretreatment": bool(meta["fell_back_to_full_pretreatment"]),
        "n_unresolved": int(meta["n_unresolved"]),
        "unresolved_rate": float(meta["unresolved_rate"]),
        "probe": meta.get("probe", ""),
        "source": meta.get("source", ""),
        "model": meta.get("model", ""),
    }


def _predictor_recall(selected: list[str], draw) -> float:
    truth = {
        name
        for name, factor in draw.factors.items()
        if factor.timing == "baseline" and factor.role == "outcome_predictor"
    }
    if not truth:
        return float("nan")
    return len(set(selected) & truth) / len(truth)


def _cate_summary(family) -> dict:
    values = family.individual_effects
    return {
        "graph": family.draw.graph,
        "n": family.draw.n,
        "seed": family.draw.seed,
        "cate_mean": float(values.mean()),
        "cate_sd": float(values.std(ddof=1)),
        "cate_min": float(values.min()),
        "cate_max": float(values.max()),
        "finite_sample_ate": family.draw.ate,
        "cate_analysis_performed": False,
    }


def summarize(rows: list[dict]) -> dict:
    groups: dict[tuple, list] = defaultdict(list)
    for row in rows:
        groups[(row["graph"], row["n"], row["arm"], row["estimator"])].append(row)
    report = {}
    for (graph, n, arm, estimator), chosen in groups.items():
        ok = [row for row in chosen if row.get("status") == "ok"]
        report.setdefault(graph, {}).setdefault(str(n), {}).setdefault(arm, {})[estimator] = _metrics(ok, len(chosen))
    return report


def _metrics(rows: list[dict], n_attempted: int) -> dict:
    if not rows:
        return {"n_ok": 0, "n_attempted": n_attempted}
    error = np.asarray([row["estimate"] - row["truth"] for row in rows], dtype=float)
    validated = [row for row in rows if row.get("validated_causal_estimate")]
    return {
        "n_ok": len(rows),
        "n_failed": n_attempted - len(rows),
        "bias": _round(error.mean()),
        "bias_se": _round(error.std(ddof=1) / np.sqrt(len(error))) if len(error) > 1 else None,
        "mae": _round(np.mean(np.abs(error))),
        "rmse": _round(np.sqrt(np.mean(error**2))),
        "coverage": _round(np.mean([row["covered"] for row in rows])),
        "mean_width": _round(np.mean([row["width"] for row in rows])),
        "mean_ess_treated": _round(np.mean([row["ess_treated"] for row in rows]), 1),
        "mean_ess_control": _round(np.mean([row["ess_control"] for row in rows]), 1),
        "mean_propensity_auroc": _round(np.nanmean([row["propensity_auroc"] for row in rows])),
        "mean_positivity_violation_rate": _round(np.mean([row["positivity_violation_rate"] for row in rows])),
        "mean_max_abs_smd": _round(np.mean([row["max_abs_smd"] for row in rows])),
        "mean_weighted_max_abs_smd": _round(np.nanmean([row["weighted_max_abs_smd"] for row in rows])),
        "mean_adjustment_precision": _round(np.mean([row["adjustment_precision"] for row in rows])),
        "mean_adjustment_recall": _round(np.mean([row["adjustment_recall"] for row in rows])),
        "mean_confounder_recall": _round(np.mean([row["confounder_recall"] for row in rows])),
        "mean_outcome_predictor_recall": _round(np.nanmean([row["outcome_predictor_recall"] for row in rows])),
        "mean_collider_inclusion": _round(np.mean([row["collider_inclusion"] for row in rows])),
        "mean_instrument_inclusion": _round(np.mean([row["instrument_inclusion"] for row in rows])),
        "mean_unresolved_rate": _round(np.mean([row["unresolved_rate"] for row in rows])),
        "incomplete_rate": _round(np.mean([row["incomplete"] for row in rows])),
        "validated_rate": _round(np.mean([row["validated_causal_estimate"] for row in rows])),
        "withheld_rate": _round(1.0 - np.mean([row["validated_causal_estimate"] for row in rows])),
        "n_validated": len(validated),
        "rmse_among_validated": _rmse(validated),
    }


def _rmse(rows: list[dict]):
    if not rows:
        return None
    error = np.asarray([row["estimate"] - row["truth"] for row in rows], dtype=float)
    return _round(np.sqrt(np.mean(error**2)))


def paired(rows: list[dict]) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    index = {(row["graph"], row["n"], row["seed"], row["arm"], row["estimator"]): row for row in ok}
    contrasts = []
    arms = sorted({row["arm"] for row in ok})
    for graph in sorted({row["graph"] for row in ok}):
        for n in sorted({row["n"] for row in ok if row["graph"] == graph}):
            for estimator in ("aipw", "ipw"):
                for arm in arms:
                    for reference in ("oracle_efficient", "full_pretreatment"):
                        if arm == reference:
                            continue
                        gaps = []
                        seeds = sorted(
                            {
                                row["seed"]
                                for row in ok
                                if row["graph"] == graph and row["n"] == n and row["estimator"] == estimator
                            }
                        )
                        for seed in seeds:
                            left = index.get((graph, n, seed, arm, estimator))
                            right = index.get((graph, n, seed, reference, estimator))
                            if left is None or right is None:
                                continue
                            gaps.append(left["abs_error"] - right["abs_error"])
                        if len(gaps) < 2:
                            continue
                        values = np.asarray(gaps, dtype=float)
                        mean = float(values.mean())
                        se = float(values.std(ddof=1) / np.sqrt(len(values)))
                        contrasts.append(
                            {
                                "graph": graph,
                                "n": n,
                                "estimator": estimator,
                                "arm": arm,
                                "reference": reference,
                                "mae_gap": _round(mean),
                                "mae_gap_se": _round(se),
                                "interval_low": _round(mean - 1.96 * se),
                                "interval_high": _round(mean + 1.96 * se),
                                "excludes_zero": bool(mean - 1.96 * se > 0 or mean + 1.96 * se < 0),
                                "n_seeds": len(gaps),
                            }
                        )
    return contrasts


def variation(rows: list[dict]) -> dict:
    ok = [row for row in rows if row.get("status") == "ok" and row["estimator"] == "aipw"]
    report = {}
    for n in sorted({row["n"] for row in ok}):
        for arm in sorted({row["arm"] for row in ok}):
            within = {}
            centers = []
            for graph in FAMILIES:
                chosen = [row["estimate"] for row in ok if row["graph"] == graph and row["n"] == n and row["arm"] == arm]
                if len(chosen) < 2:
                    continue
                values = np.asarray(chosen, dtype=float)
                within[graph] = {"mc_mean": _round(values.mean()), "mc_sd": _round(values.std(ddof=1)), "n_seeds": len(chosen)}
                centers.append(float(values.mean()))
            between = float(np.std(centers, ddof=1)) if len(centers) > 1 else float("nan")
            report.setdefault(str(n), {})[arm] = {
                "within_graph": within,
                "between_independent_families_sd": _round(between),
                "n_independent_families": len(centers),
            }
    return report


def _round(value, digits=4):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return round(float(value), digits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/milestone6_cpu.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    destination = ROOT / "outputs" / config.get("output", "milestone6_cpu.json")
    if destination.name in PROTECTED:
        raise SystemExit(f"refusing to overwrite {destination.name}")
    payload = run(config)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload), encoding="utf-8")
    print(f"wrote {destination}")
    print(f"rows {len(payload['rows'])} llm {payload['language_model_decisions']}")


if __name__ == "__main__":
    main()
