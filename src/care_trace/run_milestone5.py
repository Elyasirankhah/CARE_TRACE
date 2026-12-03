"""Held-out AIPW and IPW on the revised graphs.

Language-model arms are added only from a decision cache. This module does
not load a model and does not rank models by treatment-effect error.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from care_trace.evidence.heldout_estimation import fit_draw
from care_trace.evidence.revised_simulation import GRAPHS, INDEPENDENT_GRAPHS, TARGET_ATE, draw_graph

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
}


def run(config: dict) -> dict:
    if config.get("read_all_of_us"):
        raise RuntimeError("All of Us files are not part of this benchmark")
    rows = []
    seeds = list(range(int(config["seed_count"])))
    extra = _cached_arms(config)
    for graph in config.get("graphs", GRAPHS):
        for n in config["sample_sizes"]:
            print(f"{graph} n={n}", flush=True)
            for seed in seeds:
                draw = draw_graph(graph, int(n), int(seed))
                if abs(draw.ate - TARGET_ATE) > 1e-8:
                    raise RuntimeError(f"{graph} seed {seed} ate {draw.ate}")
                rows.extend(
                    fit_draw(
                        draw,
                        n_splits=int(config["n_splits"]),
                        seed=int(seed),
                        clip=float(config["clip"]),
                        extra_arms=extra.get(graph, {}),
                    )
                )
    return {
        "protocol": "revised-heldout-v1",
        "target_ate": TARGET_ATE,
        "graphs": list(config.get("graphs", GRAPHS)),
        "independent_graphs": list(INDEPENDENT_GRAPHS),
        "sample_sizes": config["sample_sizes"],
        "seed_count": config["seed_count"],
        "n_splits": config["n_splits"],
        "clip": config["clip"],
        "prediction_threshold": 0.35,
        "lasso_c": 0.2,
        "lasso_alpha": 0.02,
        "llm_arms": "cached" if extra else "pending_one_b200",
        "model_ranking_by_ate": False,
        "prompts_were_not_edited": True,
        "summaries": summarize(rows),
        "paired_aipw": paired(rows, "aipw"),
        "variation": variation(rows),
        "rows": rows,
    }


def _cached_arms(config: dict) -> dict[str, dict[str, list[str]]]:
    path = config.get("decision_cache")
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("repeated_inference"):
        if not payload.get("repeat_seeds") or not payload.get("aggregation"):
            raise RuntimeError("Repeated inference needs a predefined seed list and aggregation rule")
    return payload["adjustment_sets"]


def summarize(rows: list[dict]) -> dict:
    groups: dict[tuple, list] = defaultdict(list)
    for row in rows:
        groups[(row["graph"], row["n"], row["arm"], row["estimator"])].append(row)
    report = {}
    for key, chosen in groups.items():
        graph, n, arm, estimator = key
        ok = [row for row in chosen if row.get("status") == "ok"]
        report.setdefault(graph, {}).setdefault(str(n), {}).setdefault(arm, {})[estimator] = _metrics(ok, len(chosen))
    return report


def _metrics(rows: list[dict], n_attempted: int) -> dict:
    if not rows:
        return {"n_ok": 0, "n_attempted": n_attempted}
    estimate = np.asarray([row["estimate"] for row in rows], dtype=float)
    truth = np.asarray([row["truth"] for row in rows], dtype=float)
    error = estimate - truth
    return {
        "n_ok": len(rows),
        "n_failed": n_attempted - len(rows),
        "bias": float(error.mean()),
        "bias_se": float(error.std(ddof=1) / np.sqrt(len(error))) if len(error) > 1 else float("nan"),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "coverage": float(np.mean([row["covered"] for row in rows])),
        "mean_width": float(np.mean([row["width"] for row in rows])),
        "mean_ess_treated": float(np.mean([row["ess_treated"] for row in rows])),
        "mean_ess_control": float(np.mean([row["ess_control"] for row in rows])),
        "mean_propensity_auroc": float(np.nanmean([row["propensity_auroc"] for row in rows])),
        "mean_positivity_violation_rate": float(np.mean([row["positivity_violation_rate"] for row in rows])),
        "mean_max_abs_smd": float(np.mean([row["max_abs_smd"] for row in rows])),
        "mean_weighted_max_abs_smd": float(np.nanmean([row["weighted_max_abs_smd"] for row in rows])),
        "mean_adjustment_precision": float(np.mean([row["adjustment_precision"] for row in rows])),
        "mean_adjustment_recall": float(np.mean([row["adjustment_recall"] for row in rows])),
        "mean_confounder_recall": float(np.mean([row["confounder_recall"] for row in rows])),
        "mean_collider_inclusion": float(np.mean([row["collider_inclusion"] for row in rows])),
        "mean_instrument_inclusion": float(np.mean([row["instrument_inclusion"] for row in rows])),
    }


def paired(rows: list[dict], estimator: str) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok" and row["estimator"] == estimator]
    index = {(row["graph"], row["n"], row["seed"], row["arm"]): row for row in ok}
    contrasts = []
    arms = sorted({row["arm"] for row in ok if row["arm"] != "oracle_efficient"})
    for graph in sorted({row["graph"] for row in ok}):
        for n in sorted({row["n"] for row in ok if row["graph"] == graph}):
            for arm in arms:
                gaps = []
                for seed in sorted({row["seed"] for row in ok if row["graph"] == graph and row["n"] == n}):
                    left = index.get((graph, n, seed, arm))
                    right = index.get((graph, n, seed, "oracle_efficient"))
                    if left is None or right is None:
                        continue
                    gaps.append(left["abs_error"] - right["abs_error"])
                if len(gaps) < 2:
                    continue
                values = np.asarray(gaps, dtype=float)
                se = float(values.std(ddof=1) / np.sqrt(len(values)))
                mean = float(values.mean())
                contrasts.append(
                    {
                        "graph": graph,
                        "n": n,
                        "arm": arm,
                        "reference": "oracle_efficient",
                        "mae_gap_arm_minus_reference": mean,
                        "mae_gap_se": se,
                        "interval_low": mean - 1.96 * se,
                        "interval_high": mean + 1.96 * se,
                        "n_seeds": len(gaps),
                    }
                )
    return contrasts


def variation(rows: list[dict]) -> dict:
    """Separate the two independent graphs from replications of one graph."""
    ok = [row for row in rows if row.get("status") == "ok" and row["estimator"] == "aipw"]
    report = {}
    for n in sorted({row["n"] for row in ok}):
        for arm in sorted({row["arm"] for row in ok}):
            within = {}
            centers = []
            for graph in INDEPENDENT_GRAPHS:
                chosen = [row["estimate"] for row in ok if row["graph"] == graph and row["n"] == n and row["arm"] == arm]
                if len(chosen) < 2:
                    continue
                values = np.asarray(chosen, dtype=float)
                within[graph] = {
                    "mc_sd": float(values.std(ddof=1)),
                    "mc_mean": float(values.mean()),
                    "n_seeds": len(chosen),
                }
                centers.append(float(values.mean()))
            between = float(np.std(centers, ddof=1)) if len(centers) > 1 else float("nan")
            report.setdefault(str(n), {})[arm] = {"within_graph": within, "between_independent_graphs_sd": between}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/milestone5_heldout.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    destination = ROOT / "outputs" / config.get("output", "milestone5_heldout_cpu.json")
    if destination.name in PROTECTED:
        raise SystemExit(f"refusing to overwrite {destination.name}")
    payload = run(config)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
