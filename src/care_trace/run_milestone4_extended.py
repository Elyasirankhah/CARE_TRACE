"""Extended Milestone 4 benchmark.

Does not overwrite outputs/milestone4_results.json. Does not read All of Us
files. Qwen3-8B loads only when the config asks for it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from care_trace.designs import paired_mae_contrast, summarize_arm
from care_trace.evidence.graphs import baseline_names, draw_graph, oracle_names
from care_trace.evidence.hard_evidence import alias_for, evidence_label, hard_query
from care_trace.evidence.retrieve import (
    Bm25Retriever,
    FaissRetriever,
    TfidfRetriever,
    cached_embeddings,
    hashing_embed,
    mean_reciprocal_rank,
    recall_at_k,
)
from care_trace.evidence.decision_cache import cache_key, load_decisions, store_decisions
from care_trace.evidence.roles import DevelopmentReader, QwenRoleClassifier, build_prompt, macro_f1
from care_trace.evidence.selection import accepted_names, fit_arm, matrix_for, prediction_names
from care_trace.evidence.structures import STRUCTURES, StructureDraw, draw_structure
from care_trace.propensity import cross_fit_propensity, safe_auc

ROOT = Path(__file__).resolve().parents[2]

FIXED_ARMS = (
    "demographics",
    "full",
    "phrase_reader",
    "phrase_shuffled",
    "phrase_irrelevant",
    "phrase_incorrect",
    "oracle_minimal",
    "oracle_efficient",
)
SAMPLE_ARMS = ("prediction", "prediction_pretreatment")
LLM_ARMS = (
    "llm_no_retrieval",
    "llm_bm25",
    "llm_qwen_embedding",
    "llm_oracle_passages",
    "llm_shuffled",
    "llm_irrelevant",
    "llm_incorrect",
)


def _seeds(config: dict) -> list[int]:
    if "seeds" in config:
        return [int(seed) for seed in config["seeds"]]
    return list(range(int(config["seed_count"])))


def _reader(config: dict):
    if config["role_backend"] == "development_reader":
        return DevelopmentReader()
    if config["role_backend"] == "qwen3-8b":
        return QwenRoleClassifier(
            model_name=config.get("role_model", "Qwen/Qwen3-8B"),
            device=config.get("device", "cuda"),
        )
    raise ValueError(config["role_backend"])


def _query_for(draw: StructureDraw, name: str) -> str:
    return hard_query(alias_for(draw.factors[name].key, draw.split))


def _relevant(draw: StructureDraw, name: str) -> set[str]:
    return {
        passage.passage_id
        for passage in draw.passages
        if passage.variable == name
        and (
            passage.passage_id.endswith(":relevant")
            or passage.passage_id.endswith(":conflict")
        )
    }


def _rank_block(draw: StructureDraw, bonus: bool, embedder) -> dict:
    k = 3
    tfidf = TfidfRetriever(draw.passages)
    bm25 = Bm25Retriever(draw.passages)
    texts = [passage.text for passage in draw.passages]
    if embedder == "hashing":
        vectors = hashing_embed(texts)
        queries = hashing_embed([_query_for(draw, name) for name in draw.factors])
    else:
        from care_trace.evidence.retrieve import QwenEmbedding

        model = QwenEmbedding(device="cuda" if embedder == "qwen" else "cpu")
        vectors = model.embed(texts)
        queries = model.embed([_query_for(draw, name) for name in draw.factors])
    cached_embeddings(
        ROOT / "outputs" / "milestone4_extended_cache" / f"{draw.split}_{draw.structure}_{embedder}.npz",
        texts,
        vectors,
    )
    faiss_index = FaissRetriever(draw.passages, vectors)
    buckets = {"tfidf": [], "bm25": [], "faiss": []}
    for row, name in enumerate(draw.factors):
        query = _query_for(draw, name)
        relevant = _relevant(draw, name)
        lexical = {
            "tfidf": tfidf.query(query, k, bonus=bonus),
            "bm25": bm25.query(query, k, bonus=bonus),
        }
        for key, hits in lexical.items():
            ids = [hit.passage_id for hit in hits]
            buckets[key].append(
                {"recall_at_k": recall_at_k(ids, relevant, k), "mrr": mean_reciprocal_rank(ids, relevant)}
            )
        faiss_ids = [
            hit.passage_id
            for hit in faiss_index.query(queries[row], query, k, bonus=bonus)
        ]
        buckets["faiss"].append(
            {
                "recall_at_k": recall_at_k(faiss_ids, relevant, k),
                "mrr": mean_reciprocal_rank(faiss_ids, relevant),
            }
        )
    return {
        key: {
            "recall_at_3": float(np.mean([item["recall_at_k"] for item in rows])),
            "mrr": float(np.mean([item["mrr"] for item in rows])),
            "identifier_bonus": bonus,
            "n_queries": len(rows),
        }
        for key, rows in buckets.items()
    }


def _rotate_relevant(draw: StructureDraw) -> list:
    relevant = [passage for passage in draw.passages if passage.passage_id.endswith(":relevant")]
    texts = [passage.text for passage in relevant]
    moved = {passage.passage_id: texts[(index + 1) % len(texts)] for index, passage in enumerate(relevant)}
    return [
        replace(passage, text=moved[passage.passage_id]) if passage.passage_id in moved else passage
        for passage in draw.passages
    ]


def _blank_relevant(draw: StructureDraw) -> list:
    rebuilt = []
    for passage in draw.passages:
        if passage.passage_id.endswith(":relevant") or passage.passage_id.endswith(":conflict"):
            rebuilt.append(
                replace(
                    passage,
                    text="A note about cargo insurance and harbor depth, with no clinical timing.",
                )
            )
        else:
            rebuilt.append(passage)
    return rebuilt


def _swap_relevant(draw: StructureDraw) -> list:
    relevant = [passage for passage in draw.passages if passage.passage_id.endswith(":relevant")]
    texts = [passage.text for passage in relevant]
    moved = {
        passage.passage_id: texts[len(texts) - 1 - index]
        for index, passage in enumerate(relevant)
    }
    return [
        replace(passage, text=moved[passage.passage_id]) if passage.passage_id in moved else passage
        for passage in draw.passages
    ]


def _decide(draw: StructureDraw, passages, reader, k: int, mode: str, embedding_device: str) -> list:
    by_id = {passage.passage_id: passage for passage in passages}
    retriever = Bm25Retriever(passages) if mode == "bm25" else None
    faiss_index = None
    query_vectors = None
    if mode == "qwen_embedding":
        from care_trace.evidence.retrieve import QwenEmbedding

        embedder = QwenEmbedding(device=embedding_device)
        vectors = embedder.embed([passage.text for passage in passages])
        faiss_index = FaissRetriever(passages, vectors)
        query_vectors = {
            name: embedder.embed([_query_for(draw, name)])[0] for name in draw.factors
        }
    decisions = []
    for name in draw.factors:
        if mode == "none":
            hits = []
        elif mode == "bm25":
            hits = retriever.query(_query_for(draw, name), k, bonus=False)
        else:
            hits = faiss_index.query(query_vectors[name], _query_for(draw, name), k, bonus=False)
        decisions.append(reader.decide(name, hits, by_id))
    return decisions


def _classify(draw: StructureDraw, decisions: list) -> dict:
    y_true = [
        evidence_label(draw.factors[decision.variable].role, draw.factors[decision.variable].evidence)
        for decision in decisions
    ]
    y_pred = [decision.role for decision in decisions]
    metrics = macro_f1(y_true, y_pred)
    selected = set(accepted_names(decisions))
    evidence_confounders = {
        name
        for name, factor in draw.factors.items()
        if evidence_label(factor.role, factor.evidence) == "confounder" and factor.timing == "baseline"
    }
    metrics["adjustment_vs_evidence_confounders"] = _set_scores(selected, evidence_confounders)
    metrics["adjustment_vs_minimal"] = _set_scores(selected, set(draw.groups["oracle_minimal"]))
    metrics["adjustment_vs_efficient"] = _set_scores(selected, set(draw.groups["oracle_efficient"]))
    metrics["citation_failures"] = int(sum(not decision.citation_ok for decision in decisions))
    metrics["n_adjust"] = len(selected)
    return metrics


def _set_scores(selected: set[str], truth: set[str]) -> dict:
    tp = len(selected & truth)
    return {
        "precision": tp / len(selected) if selected else 0.0,
        "recall": tp / len(truth) if truth else float("nan"),
    }


def _phrase_sets(draw: StructureDraw, k: int) -> dict[str, list[str]]:
    reader = DevelopmentReader()
    packs = {
        "phrase_reader": draw.passages,
        "phrase_shuffled": _rotate_relevant(draw),
        "phrase_irrelevant": _blank_relevant(draw),
        "phrase_incorrect": _swap_relevant(draw),
    }
    columns = {}
    decisions = {}
    for arm, passages in packs.items():
        chosen = _decide(draw, passages, reader, k, "bm25", embedding_device="cpu")
        decisions[arm] = chosen
        columns[arm] = draw.groups["demographics"] + accepted_names(chosen)
    return {"columns": columns, "decisions": decisions}


def _pretreatment_names(draw: StructureDraw) -> list[str]:
    return [name for name, factor in draw.factors.items() if factor.timing == "baseline"]


def _oracle_hits(draw: StructureDraw, name: str):
    hits = []
    for passage in draw.passages:
        if passage.variable == name and (
            passage.passage_id.endswith(":relevant") or passage.passage_id.endswith(":conflict")
        ):
            hits.append(type("Hit", (), {"passage_id": passage.passage_id})())
    return hits


def _llm_payload(draw: StructureDraw, passages, mode: str) -> str:
    blocks = []
    for name in draw.factors:
        if mode == "oracle":
            shown = [
                passage
                for passage in passages
                if passage.variable == name
                and (
                    passage.passage_id.endswith(":relevant")
                    or passage.passage_id.endswith(":conflict")
                )
            ]
        elif mode == "none":
            shown = []
        else:
            shown = passages
        blocks.append(build_prompt(name, shown if mode in {"none", "oracle"} else []))
        blocks.append("\n".join(passage.passage_id + passage.text for passage in passages))
    return f"{draw.structure}|{draw.split}|{mode}|" + "\n".join(blocks)


def _llm_sets(
    draw: StructureDraw, reader, k: int, cache_dir: Path, embedding_device: str
) -> dict:
    packs = {
        "llm_no_retrieval": (draw.passages, "none"),
        "llm_bm25": (draw.passages, "bm25"),
        "llm_qwen_embedding": (draw.passages, "qwen_embedding"),
        "llm_oracle_passages": (draw.passages, "oracle"),
        "llm_shuffled": (_rotate_relevant(draw), "bm25"),
        "llm_irrelevant": (_blank_relevant(draw), "bm25"),
        "llm_incorrect": (_swap_relevant(draw), "bm25"),
    }
    columns = {}
    decisions = {}
    for arm, (passages, mode) in packs.items():
        key = cache_key(draw.structure, draw.split, arm, _llm_payload(draw, passages, mode))
        path = cache_dir / f"{key}.json"
        chosen = load_decisions(path)
        if chosen is None:
            if mode == "oracle":
                by_id = {passage.passage_id: passage for passage in passages}
                chosen = [
                    reader.decide(name, _oracle_hits(draw, name), by_id) for name in draw.factors
                ]
            else:
                chosen = _decide(draw, passages, reader, k, mode, embedding_device)
            store_decisions(path, chosen)
            reloaded = load_decisions(path)
            if reloaded != chosen:
                raise RuntimeError(f"cached decisions for {arm} did not reload")
            chosen = reloaded
        decisions[arm] = chosen
        columns[arm] = draw.groups["demographics"] + accepted_names(chosen)
    return {"columns": columns, "decisions": decisions}


def _smoke_mechanism() -> dict:
    """Same held-out smoke graph as Milestone 4. Not a new design."""
    rows = []
    for seed in range(4):
        draw = draw_graph("heldout", n=500, seed=seed)
        minimal = oracle_names(draw)
        full = baseline_names(draw)
        predictor = [name for name in full if name.endswith("_predictor")]
        instrument = [name for name in full if name.endswith("_site")]
        proxy = [name for name in draw.columns if name.endswith("_proxy")]
        sets = {
            "oracle_confounders": minimal,
            "confounders_plus_predictor": minimal + predictor,
            "confounders_plus_instrument": minimal + instrument,
            "full_baseline": full,
            "full_baseline_plus_proxy": full + proxy,
        }
        for arm, names in sets.items():
            fitted = fit_arm(draw, names, n_splits=5, seed=seed, clip=0.001)
            rows.append({"seed": seed, "arm": arm, **fitted})
    summary = {arm: summarize_arm(rows, arm) for arm in (
        "oracle_confounders",
        "confounders_plus_predictor",
        "confounders_plus_instrument",
        "full_baseline",
        "full_baseline_plus_proxy",
    )}
    probe = draw_graph("heldout", n=4000, seed=0)
    proxy_name = next(name for name in probe.columns if name.endswith("_proxy"))
    proxy_corr = float(np.corrcoef(probe.columns[proxy_name], probe.treatment)[0, 1])
    proxy_features = matrix_for(probe, baseline_names(probe) + [proxy_name])
    proxy_ps = cross_fit_propensity(proxy_features, probe.treatment, n_splits=5, seed=0)
    oracle_ps = cross_fit_propensity(
        matrix_for(probe, oracle_names(probe)), probe.treatment, n_splits=5, seed=0
    )
    large_rows = []
    for seed in range(8):
        draw = draw_graph("heldout", n=4000, seed=seed)
        minimal = oracle_names(draw)
        full = baseline_names(draw)
        predictor = [name for name in full if name.endswith("_predictor")]
        instrument = [name for name in full if name.endswith("_site")]
        proxy = [name for name in draw.columns if name.endswith("_proxy")]
        sets = {
            "oracle_confounders": minimal,
            "confounders_plus_predictor": minimal + predictor,
            "confounders_plus_instrument": minimal + instrument,
            "full_baseline": full,
            "full_baseline_plus_proxy": full + proxy,
        }
        for arm, names in sets.items():
            fitted = fit_arm(draw, names, n_splits=5, seed=seed, clip=0.001)
            large_rows.append({"seed": seed, "arm": arm, **fitted})
    large_summary = {
        arm: summarize_arm(large_rows, arm)
        for arm in (
            "oracle_confounders",
            "confounders_plus_predictor",
            "confounders_plus_instrument",
            "full_baseline",
            "full_baseline_plus_proxy",
        )
    }
    weight_checks = {}
    for structure in ("leakage", "collider_bias"):
        draw = draw_structure(structure, "heldout", n=2000, seed=0)
        fitted = fit_arm(draw, draw.groups["full"], n_splits=5, seed=0, clip=0.001)
        weight_checks[structure] = {
            "ess_ratio": fitted["ess_ratio"],
            "propensity_auroc": fitted["propensity_auroc"],
            "max_abs_smd": fitted["max_abs_smd"],
            "weight_p50": fitted["weight_p50"],
            "weight_p99": fitted["weight_p99"],
            "weight_max": fitted["weight_max"],
            "abs_error": fitted["abs_error"],
        }
    return {
        "heldout_n500_seeds_0_to_3": summary,
        "heldout_n4000_seeds_0_to_7": large_summary,
        "proxy_correlation_with_treatment_n4000": proxy_corr,
        "propensity_auroc_oracle_confounders_n4000": safe_auc(probe.treatment, oracle_ps),
        "propensity_auroc_baseline_plus_proxy_n4000": safe_auc(probe.treatment, proxy_ps),
        "oracle_excludes_predictor_and_instrument": True,
        "full_baseline_includes_predictor_and_instrument": True,
        "proxy_is_post_treatment": True,
        "weight_checks_n2000": weight_checks,
        "misspecification_note": (
            "A pretreatment predictor that is independent of treatment changes "
            "residual variance, not the conditional mean of the outcome given "
            "the confounders. Omitting it is an efficiency loss. Omitting the "
            "instrument misspecifies the propensity. Conditioning on the "
            "post-treatment proxy misspecifies the outcome model."
        ),
    }


def run(config: dict) -> dict:
    if config.get("verify_freeze", False):
        from care_trace.evidence.freeze import verify_freeze

        verify_freeze()
    seeds = _seeds(config)
    k = int(config["retrieve_k"])
    run_llm = bool(config.get("run_llm", False))
    reader = _reader(config) if run_llm else None
    retrieval = {}
    classification = {}
    fixed_columns = {}
    rows = []
    for split in config["splits"]:
        retrieval[split] = {}
        for structure in config["structures"]:
            template = draw_structure(structure, split, n=200, seed=0)
            retrieval[split][structure] = {
                "main_no_identifier_bonus": _rank_block(template, bonus=False, embedder="hashing"),
                "identifier_bonus_baseline": _rank_block(template, bonus=True, embedder="hashing"),
            }
            if split != "heldout":
                continue
            phrase = _phrase_sets(template, k)
            classification[structure] = {
                arm: _classify(template, decisions)
                for arm, decisions in phrase["decisions"].items()
            }
            columns = {
                "demographics": template.groups["demographics"],
                "pretreatment": _pretreatment_names(template),
                "full": template.groups["full"],
                "oracle_minimal": template.groups["oracle_minimal"],
                "oracle_efficient": template.groups["oracle_efficient"],
                **phrase["columns"],
            }
            if run_llm:
                llm = _llm_sets(
                    template,
                    reader,
                    k,
                    ROOT / "outputs" / "milestone4_llm_cache",
                    config.get("embedding_device", "cuda"),
                )
                columns.update(llm["columns"])
                for arm, decisions in llm["decisions"].items():
                    classification[structure][arm] = _classify(template, decisions)
            fixed_columns[structure] = columns
            arms = list(columns) + list(SAMPLE_ARMS)
            for n in config["sample_sizes"]:
                print(f"{structure} n={n}", flush=True)
                for seed in seeds:
                    draw = draw_structure(structure, split, n=int(n), seed=int(seed))
                    screened = prediction_names(draw, float(config["prediction_abs_corr_min"]))
                    pretreatment = set(_pretreatment_names(draw))
                    varying = {
                        "prediction": screened,
                        "prediction_pretreatment": [name for name in screened if name in pretreatment],
                    }
                    for arm in arms:
                        names = varying[arm] if arm in varying else columns[arm]
                        fitted = fit_arm(
                            draw,
                            names,
                            n_splits=int(config["n_splits"]),
                            seed=int(seed),
                            clip=float(config["clip"]),
                        )
                        rows.append(
                            {
                                "structure": structure,
                                "n": int(n),
                                "seed": int(seed),
                                "arm": arm,
                                **fitted,
                            }
                        )
    summary = {}
    contrasts = {}
    diagnostics = {}
    for structure in config["structures"]:
        summary[structure] = {}
        contrasts[structure] = {}
        diagnostics[structure] = {}
        for n in config["sample_sizes"]:
            selected = [
                row for row in rows if row["structure"] == structure and row["n"] == int(n)
            ]
            arms = sorted({row["arm"] for row in selected})
            summary[structure][str(n)] = {arm: summarize_arm(selected, arm) for arm in arms}
            diagnostics[structure][str(n)] = {
                arm: {
                    "mean_ess_ratio": float(np.mean([row["ess_ratio"] for row in selected if row["arm"] == arm])),
                    "mean_propensity_auroc": float(
                        np.mean([row["propensity_auroc"] for row in selected if row["arm"] == arm])
                    ),
                    "mean_max_abs_smd": float(
                        np.mean([row["max_abs_smd"] for row in selected if row["arm"] == arm])
                    ),
                }
                for arm in arms
            }
            contrasts[structure][str(n)] = {
                "full_versus_minimal": paired_mae_contrast(selected, "oracle_minimal", "full"),
                "efficient_versus_minimal": paired_mae_contrast(
                    selected, "oracle_minimal", "oracle_efficient"
                ),
                "pretreatment_versus_full": paired_mae_contrast(selected, "full", "pretreatment"),
                "phrase_versus_pretreatment": paired_mae_contrast(
                    selected, "pretreatment", "phrase_reader"
                ),
                "prediction_versus_full": paired_mae_contrast(selected, "full", "prediction"),
                "prediction_pretreatment_versus_pretreatment": paired_mae_contrast(
                    selected, "pretreatment", "prediction_pretreatment"
                ),
                "shuffled_versus_phrase": paired_mae_contrast(
                    selected, "phrase_reader", "phrase_shuffled"
                ),
            }
            present = {row["arm"] for row in selected}
            for arm in LLM_ARMS:
                if arm in present:
                    contrasts[structure][str(n)][f"{arm}_versus_pretreatment"] = paired_mae_contrast(
                        selected, "pretreatment", arm
                    )
                    contrasts[structure][str(n)][f"{arm}_versus_efficient"] = paired_mae_contrast(
                        selected, "oracle_efficient", arm
                    )
    return {
        "role_backend": config["role_backend"],
        "qwen3_8b_loaded": run_llm,
        "embedding_for_cpu_retrieval": "hashing",
        "identifier_bonus_in_main_retrieval": False,
        "estimand": "static total ATE",
        "estimator": "cross_fit_aipw",
        "smoke_mechanism": _smoke_mechanism(),
        "retrieval": retrieval,
        "classification": classification,
        "summary": summary,
        "diagnostics": diagnostics,
        "contrasts": contrasts,
        "n_rows": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/milestone4_extended.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    result = run(config)
    out = ROOT / "outputs" / config.get("output", "milestone4_extended_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=_json_default), encoding="utf-8")
    print(f"wrote {out}")


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(type(value))


if __name__ == "__main__":
    main()
