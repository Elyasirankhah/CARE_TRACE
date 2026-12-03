"""Three-model diagnostic on the new development cases.

This does not read the previous held-out graphs and does not write
outputs/milestone4_qwen_extended_results.json or the CPU result files.
Held-out treatment-effect fitting is refused here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from care_trace.evidence.corpus import synthetic_passage
from care_trace.evidence.retrieve import Bm25Retriever, FaissRetriever
from care_trace.evidence.revised_cases import development_cases, heldout_cases, leakage_hits, should_adjust
from care_trace.evidence.revised_models import DIAGNOSTIC_MODELS, complete_with_model
from care_trace.evidence.revised_policy import finalize, no_retrieval_prompt, parse_completion, record_to_dict, retrieval_prompt
from care_trace.evidence.revised_score import retrieval_summary, summarize_records

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("no_retrieval", "bm25", "qwen_embedding", "oracle_passages")
MAX_NEW_TOKENS = 800


def corpus_passages(cases):
    passages = []
    for case in cases:
        for passage in case.passages:
            passages.append(
                synthetic_passage(passage.passage_id, case.case_id, passage.text, "revised-development")
            )
    return passages


def rank_bm25(cases) -> dict[str, list[str]]:
    passages = corpus_passages(cases)
    retriever = Bm25Retriever(passages)
    return {
        case.case_id: [hit.passage_id for hit in retriever.query(case.query(), 3, bonus=False)]
        for case in cases
    }


def rank_embeddings(cases, vectors: np.ndarray, query_vectors: np.ndarray) -> dict[str, list[str]]:
    passages = corpus_passages(cases)
    index = FaissRetriever(passages, vectors)
    ranked = {}
    for row, case in enumerate(cases):
        hits = index.query(query_vectors[row], case.query(), 3, bonus=False)
        ranked[case.case_id] = [hit.passage_id for hit in hits]
    return ranked


def passage_library(cases) -> dict:
    return {passage.passage_id: passage for case in cases for passage in case.passages}


def prompts_for(case, rankings: dict[str, dict[str, list[str]]], library: dict) -> dict[str, str]:
    def shown(ids: list[str]):
        return [library[item] for item in ids if item in library]

    oracle = [passage for passage in case.passages if passage.supports]
    return {
        "no_retrieval": no_retrieval_prompt(case),
        "bm25": retrieval_prompt(case, shown(rankings["bm25"][case.case_id])),
        "qwen_embedding": retrieval_prompt(case, shown(rankings.get("qwen_embedding", {}).get(case.case_id, []))),
        "oracle_passages": retrieval_prompt(case, oracle),
    }


def supplied_ids(case, arm: str, rankings: dict[str, dict[str, list[str]]]) -> set[str]:
    if arm == "no_retrieval":
        return set()
    if arm == "oracle_passages":
        return case.supporting_ids()
    return set(rankings.get(arm, {}).get(case.case_id, []))


def heldout_sets() -> dict:
    """Identity check only. Does not fit treatment effects."""
    cases = heldout_cases()
    graphs = {
        "arrival_clock": [case for case in cases if case.case_id in {f"h{i:02d}" for i in range(1, 7)}],
        "face_sheet_clock": [case for case in cases if case.case_id in {f"h{i:02d}" for i in range(7, 11)}],
    }
    report = {}
    for name, group in graphs.items():
        pretreatment = [case.case_id for case in group if case.known_timing == "baseline"]
        efficient = [case.case_id for case in group if should_adjust(case)]
        minimal = [
            case.case_id
            for case in group
            if case.true_role == "confounder" and case.known_timing == "baseline"
        ]
        report[name] = {
            "pretreatment": pretreatment,
            "prediction_pretreatment_screen": "absolute correlation at least 0.35, then pretreatment only",
            "oracle_minimal": minimal,
            "oracle_efficient": efficient,
            "pretreatment_contains_instrument_or_baseline_collider": any(
                case.case_id in pretreatment and case.true_role in {"instrument", "collider"}
                for case in group
            ),
        }
    return report


def run(config: dict, completions: dict | None = None, embedding_vectors: dict | None = None) -> dict:
    if config.get("fit_heldout_ate"):
        raise RuntimeError(
            "Held-out treatment-effect fitting is locked. Run the diagnostic first. "
            "The previous GPU file is kept as a failed pipeline experiment."
        )
    cases = development_cases()
    hits = leakage_hits(cases) + leakage_hits(heldout_cases())
    if hits:
        raise RuntimeError(f"model-facing text contains a role token: {hits[:5]}")
    rankings = {"bm25": rank_bm25(cases)}
    retrieval = {"bm25": retrieval_summary(rankings["bm25"], cases)}
    if embedding_vectors is not None:
        rankings["qwen_embedding"] = rank_embeddings(
            cases, embedding_vectors["passages"], embedding_vectors["queries"]
        )
        retrieval["qwen_embedding"] = retrieval_summary(rankings["qwen_embedding"], cases)
    if completions is None:
        completions = _generate(cases, rankings, config)
        if "qwen_embedding" in rankings:
            retrieval["qwen_embedding"] = retrieval_summary(rankings["qwen_embedding"], cases)
    records = []
    for model_name, arms in completions.items():
        for case in cases:
            for arm in ARMS:
                if arm not in arms or case.case_id not in arms[arm]:
                    continue
                payload = arms[arm][case.case_id]
                parsed = parse_completion(payload["text"], bool(payload["truncated"]))
                record = finalize(case, arm, parsed, supplied_ids(case, arm, rankings))
                row = record_to_dict(record)
                row["model"] = model_name
                records.append(row)
    summaries = {}
    for model_name in completions:
        summaries[model_name] = {}
        for arm in ARMS:
            chosen = [row for row in records if row["model"] == model_name and row["arm"] == arm]
            if not chosen:
                continue
            summaries[model_name][arm] = summarize_records(_records_from_rows(chosen), cases)
    return {
        "protocol": "revised-diagnostic-v1",
        "previous_gpu_result_preserved": "outputs/milestone4_qwen_extended_results.json",
        "n_cases": len(cases),
        "leakage_hits": hits,
        "retrieval": retrieval,
        "heldout_sets_not_fit": heldout_sets(),
        "summaries": summaries,
        "records": records,
    }


def _records_from_rows(rows: list[dict]):
    from care_trace.evidence.revised_policy import DecisionRecord

    return [
        DecisionRecord(
            case_id=row["case_id"],
            arm=row["arm"],
            known_timing=row["known_timing"],
            true_role=row["true_role"],
            raw_text=row["raw_text"],
            json_valid=row["json_valid"],
            generated_role=row["generated_role"],
            generated_timing=row["generated_timing"],
            generated_adjustment=row["generated_adjustment"],
            generated_citations=tuple(row["generated_citations"]),
            citation_status=row["citation_status"],
            citation_valid=row["citation_valid"],
            truncated=row["truncated"],
            rejection=row["rejection"],
            final_adjustment=row["final_adjustment"],
        )
        for row in rows
    ]


def _generate(cases, rankings: dict, config: dict) -> dict:
    from care_trace.evidence.retrieve import QwenEmbedding

    texts = [passage.text for passage in corpus_passages(cases)]
    queries = [case.query() for case in cases]
    embedder = QwenEmbedding(model_name=config.get("embedding_model", "Qwen/Qwen3-Embedding-0.6B"), device="cuda")
    passage_vectors = embedder.embed(texts)
    query_vectors = embedder.embed(queries)
    rankings["qwen_embedding"] = rank_embeddings(cases, passage_vectors, query_vectors)
    del embedder
    completions: dict[str, dict] = {}
    selected = config.get("models", [item["name"] for item in DIAGNOSTIC_MODELS])
    specs = [item for item in DIAGNOSTIC_MODELS if item["name"] in selected]
    for spec in specs:
        completions[spec["name"]] = {arm: {} for arm in ARMS}
        prompts = []
        index = []
        library = passage_library(cases)
        for case in cases:
            built = prompts_for(case, rankings, library)
            for arm in ARMS:
                prompts.append(built[arm])
                index.append((arm, case.case_id))
        limit = int(spec.get("max_new_tokens", config.get("max_new_tokens", MAX_NEW_TOKENS)))
        produced = complete_with_model(spec, prompts, limit)
        for (arm, case_id), item in zip(index, produced):
            completions[spec["name"]][arm][case_id] = item
    return completions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/milestone4_diagnostic.json")
    parser.add_argument("--heldout-ate", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.heldout_ate or config.get("fit_heldout_ate"):
        raise SystemExit(
            "Held-out treatment-effect evaluation is not part of this job. "
            "The diagnostic has to be accepted first."
        )
    result = run(config)
    out = ROOT / "outputs" / config.get("output", "milestone4_diagnostic_results.json")
    forbidden = {
        "milestone4_results.json",
        "milestone4_extended_results.json",
        "milestone4_frozen_cpu.json",
        "milestone4_qwen_extended_results.json",
        "milestone4_qwen_smoke.json",
    }
    if out.name in forbidden:
        raise SystemExit(f"refusing to overwrite {out.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
