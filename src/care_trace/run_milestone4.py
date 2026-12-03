"""Milestone 4 development run.

The default config does not load Qwen weights and does not read All of Us
files. Qwen3-8B is selected only by configs/milestone4_qwen.json, which
refuses a GPU smaller than 20 GiB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from care_trace.designs import paired_mae_contrast, summarize_arm
from care_trace.evidence.graphs import draw_graph
from care_trace.evidence.retrieve import (
    Bm25Retriever,
    FaissRetriever,
    TfidfRetriever,
    cached_embeddings,
    hashing_embed,
    mean_reciprocal_rank,
    query_text,
    recall_at_k,
    relevant_ids,
)
from care_trace.evidence.roles import DevelopmentReader, QwenRoleClassifier, macro_f1
from care_trace.evidence.selection import arm_columns, fit_arm

ROOT = Path(__file__).resolve().parents[2]
ARMS = (
    "demographics",
    "full_clinical",
    "prediction",
    "llm_no_evidence",
    "care_trace",
    "care_trace_shuffled",
    "care_trace_irrelevant",
    "care_trace_incorrect",
    "oracle",
)


def _reader(config: dict):
    backend = config["role_backend"]
    if backend == "development_reader":
        return DevelopmentReader()
    if backend == "qwen3-8b":
        return QwenRoleClassifier(
            model_name=config.get("role_model", "Qwen/Qwen3-8B"),
            device=config.get("device", "cuda"),
        )
    raise ValueError(f"unknown role backend: {backend}")


def _retrieval(passages, config: dict) -> dict:
    k = int(config["retrieve_k"])
    variables = sorted({passage.variable for passage in passages if passage.variable})
    tfidf = TfidfRetriever(passages)
    bm25 = Bm25Retriever(passages)
    vectors = hashing_embed([passage.text for passage in passages])
    cache = ROOT / "outputs" / "milestone4_cache" / f"{config['embedding_backend']}.npz"
    if config["embedding_backend"] == "hashing":
        vectors = cached_embeddings(cache, [passage.text for passage in passages], vectors)
        query_vectors = hashing_embed([query_text(name) for name in variables])
    elif config["embedding_backend"] == "qwen3-embedding-0.6b":
        from care_trace.evidence.retrieve import QwenEmbedding

        embedder = QwenEmbedding(device=config.get("embedding_device", "cpu"))
        vectors = embedder.embed([passage.text for passage in passages])
        vectors = cached_embeddings(cache, [passage.text for passage in passages], vectors)
        query_vectors = embedder.embed([query_text(name) for name in variables])
    else:
        raise ValueError(f"unknown embedding backend: {config['embedding_backend']}")
    faiss_index = FaissRetriever(passages, vectors)
    scores = {"tfidf": [], "bm25": [], "faiss": []}
    for row, variable in enumerate(variables):
        relevant = relevant_ids(passages, variable)
        query = query_text(variable)
        for name, hits in {
            "tfidf": tfidf.query(query, k),
            "bm25": bm25.query(query, k),
        }.items():
            ids = [hit.passage_id for hit in hits]
            scores[name].append(
                {"recall_at_k": recall_at_k(ids, relevant, k), "mrr": mean_reciprocal_rank(ids, relevant)}
            )
        faiss_ids = [
            hit.passage_id for hit in faiss_index.query(query_vectors[row], query, k)
        ]
        scores["faiss"].append(
            {
                "recall_at_k": recall_at_k(faiss_ids, relevant, k),
                "mrr": mean_reciprocal_rank(faiss_ids, relevant),
            }
        )
    summary = {}
    for name, rows in scores.items():
        summary[name] = {
            "recall_at_k": float(np.mean([row["recall_at_k"] for row in rows])),
            "mrr": float(np.mean([row["mrr"] for row in rows])),
            "k": k,
            "n_queries": len(rows),
        }
    return summary


def _classification(decisions, draw) -> dict:
    y_true = [draw.truth[decision.variable].role for decision in decisions]
    y_pred = [decision.role for decision in decisions]
    metrics = macro_f1(y_true, y_pred)
    oracle = {
        name
        for name, spec in draw.truth.items()
        if spec.role == "confounder" and spec.timing == "baseline"
    }
    selected = {
        decision.variable
        for decision in decisions
        if decision.adjustment == "adjust" and decision.role == "confounder" and decision.timing == "baseline"
    }
    tp = len(selected & oracle)
    metrics["adjustment_precision"] = tp / len(selected) if selected else 0.0
    metrics["adjustment_recall"] = tp / len(oracle) if oracle else 0.0
    metrics["n_adjust"] = len(selected)
    metrics["citation_failures"] = int(sum(not decision.citation_ok for decision in decisions))
    return metrics


def run(config: dict) -> dict:
    reader = _reader(config)
    retrieval = {}
    classification = {}
    rows = []
    column_sets = {}
    for graph_name in config["graphs"]:
        example = draw_graph(graph_name, n=int(config["n"]), seed=int(config["seeds"][0]))
        retrieval[graph_name] = _retrieval(example.passages, config)
        for seed in config["seeds"]:
            draw = draw_graph(graph_name, n=int(config["n"]), seed=int(seed))
            packed = arm_columns(
                draw,
                reader,
                k=int(config["retrieve_k"]),
                prediction_threshold=float(config["prediction_abs_corr_min"]),
            )
            decisions = packed.pop("_decisions")
            if seed == config["seeds"][0]:
                classification[graph_name] = {
                    arm: _classification(items, draw) for arm, items in decisions.items()
                }
                column_sets[graph_name] = {
                    arm: names for arm, names in packed.items()
                }
            for arm in ARMS:
                fitted = fit_arm(
                    draw,
                    packed[arm],
                    n_splits=int(config["n_splits"]),
                    seed=int(seed),
                    clip=float(config["clip"]),
                )
                rows.append({"graph": graph_name, "seed": int(seed), "arm": arm, **fitted})
    heldout_rows = [row for row in rows if row["graph"] == "heldout"]
    summary = {arm: summarize_arm(heldout_rows, arm) for arm in ARMS}
    contrasts = {
        "shuffled_versus_care_trace": paired_mae_contrast(
            heldout_rows, "care_trace", "care_trace_shuffled"
        ),
        "irrelevant_versus_care_trace": paired_mae_contrast(
            heldout_rows, "care_trace", "care_trace_irrelevant"
        ),
        "incorrect_versus_care_trace": paired_mae_contrast(
            heldout_rows, "care_trace", "care_trace_incorrect"
        ),
    }
    diagnostics = {}
    for arm in ARMS:
        selected = [row for row in heldout_rows if row["arm"] == arm]
        diagnostics[arm] = {
            "mean_ess_ratio": float(np.mean([row["ess_ratio"] for row in selected])),
            "mean_propensity_auroc": float(np.mean([row["propensity_auroc"] for row in selected])),
            "mean_max_abs_smd": float(np.mean([row["max_abs_smd"] for row in selected])),
        }
    return {
        "role_backend": config["role_backend"],
        "embedding_backend": config["embedding_backend"],
        "qwen3_8b_loaded": config["role_backend"] == "qwen3-8b",
        "estimand": "static ATE",
        "estimator": "cross_fit_aipw",
        "retrieval": retrieval,
        "classification": classification,
        "column_sets_first_seed": column_sets,
        "heldout_summary": summary,
        "heldout_diagnostics": diagnostics,
        "negative_control_contrasts": contrasts,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/milestone4.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    result = run(config)
    out = ROOT / "outputs" / "milestone4_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    serializable = json.loads(json.dumps(result, default=_json_default))
    out.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(json.dumps({key: serializable[key] for key in (
        "role_backend",
        "embedding_backend",
        "qwen3_8b_loaded",
        "retrieval",
        "heldout_summary",
        "heldout_diagnostics",
        "negative_control_contrasts",
    )}, indent=2))
    print(f"wrote {out}")


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(type(value))


if __name__ == "__main__":
    main()
