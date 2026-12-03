"""Milestone 6 language-model cache. One model per process.

Uses the frozen Milestone 5 prompts, decoding, and generation limits.
GPT-OSS-120B and Qwen3-235B AWQ are the only models. Decisions are cached
once per model, arm, and case. This does not fit treatment effects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from care_trace.evidence.milestone6_cases import milestone6_cases
from care_trace.evidence.revised_controls import control_passages
from care_trace.evidence.revised_policy import finalize, no_retrieval_prompt, parse_completion, record_to_dict, retrieval_prompt
from care_trace.run_milestone4_diagnostic import prompts_for, rank_bm25
from care_trace.run_milestone5_heldout_llm import QWEN_DECODING, _awq

ROOT = Path(__file__).resolve().parents[2]
PRIMARY_MODELS = ("gpt-oss-120b", "qwen3-235b-awq")
CONTROL_ARMS = ("irrelevant", "shuffled", "incorrect", "insufficient", "conflicting")
OUTPUT_NAME = "milestone6_decisions.json"


def prompts(cases, rankings: dict | None = None) -> dict[str, dict[str, str]]:
    rankings = {"bm25": rank_bm25(cases), "qwen_embedding": {}, **(rankings or {})}
    library = {passage.passage_id: passage for case in cases for passage in case.passages}
    controls = {mode: control_passages(cases, mode, seed=0) for mode in CONTROL_ARMS}
    built = {}
    for case in cases:
        standard = prompts_for(case, rankings, library)
        built[case.case_id] = dict(standard)
        for mode, shown in controls.items():
            built[case.case_id][mode] = retrieval_prompt(case, shown[case.case_id])
        built[case.case_id]["no_retrieval"] = no_retrieval_prompt(case)
    return built


def supplied(cases, rankings: dict | None = None) -> dict[str, dict[str, set[str]]]:
    from care_trace.run_milestone4_diagnostic import supplied_ids

    rankings = {"bm25": rank_bm25(cases), **(rankings or {})}
    controls = {mode: control_passages(cases, mode, seed=0) for mode in CONTROL_ARMS}
    table = {}
    for case in cases:
        table[case.case_id] = {
            "no_retrieval": set(),
            "bm25": supplied_ids(case, "bm25", rankings),
            "qwen_embedding": set(rankings.get("qwen_embedding", {}).get(case.case_id, [])),
            "oracle_passages": set(case.supporting_ids()),
        }
        for mode, shown in controls.items():
            table[case.case_id][mode] = {passage.passage_id for passage in shown[case.case_id]}
    return table


def cache_from_completions(completions: dict, cases, rankings: dict | None = None) -> dict:
    supply = supplied(cases, rankings)
    records = []
    for model, arms in completions.items():
        if model not in PRIMARY_MODELS:
            raise RuntimeError(f"{model} is not a Milestone 6 model")
        for arm, by_case in arms.items():
            for case in cases:
                if case.case_id not in by_case:
                    continue
                payload = by_case[case.case_id]
                parsed = parse_completion(payload["text"], bool(payload["truncated"]))
                record = finalize(case, arm, parsed, supply[case.case_id][arm])
                row = record_to_dict(record)
                row["model"] = model
                row["raw_text"] = payload["text"]
                records.append(row)
    return {
        "protocol": "milestone6-reliability-v1",
        "repeated_inference": False,
        "aggregation": QWEN_DECODING["aggregation"],
        "qwen_decoding": QWEN_DECODING,
        "primary_models": list(PRIMARY_MODELS),
        "records": records,
        "model_ranking_by_ate": False,
        "prompts_were_not_edited": True,
    }


def manifest(models: list[str]) -> dict:
    cases = milestone6_cases()
    built = prompts(cases)
    arms = sorted({arm for case in built.values() for arm in case})
    return {
        "n_cases": len(cases),
        "n_families": 6,
        "arms": arms,
        "models": models,
        "n_prompts": len(cases) * len(arms) * len(models),
        "qwen_decoding": QWEN_DECODING,
        "gpt_oss": "greedy, max_new_tokens 800, native MXFP4, dtype auto",
        "repeated_inference": False,
        "one_b200": True,
        "output": OUTPUT_NAME,
    }


def _flatten(built: dict, pending: set[tuple[str, str]]) -> tuple[list[str], list[tuple[str, str]]]:
    prompts_out = []
    index = []
    for case_id, arms in built.items():
        for arm, text in arms.items():
            if (arm, case_id) not in pending:
                continue
            prompts_out.append(text)
            index.append((arm, case_id))
    return prompts_out, index


def _embed_rankings(cases) -> dict[str, list[str]]:
    from care_trace.evidence.retrieve import QwenEmbedding
    from care_trace.run_milestone4_diagnostic import corpus_passages, rank_embeddings

    embedder = QwenEmbedding(device="cuda")
    passages = corpus_passages(cases)
    vectors = embedder.embed([passage.text for passage in passages])
    queries = embedder.embed([case.query() for case in cases])
    ranked = rank_embeddings(cases, vectors, queries)
    del embedder
    return ranked


def _merge(cache: dict) -> None:
    destination = ROOT / "outputs" / OUTPUT_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        incoming = {(row["model"], row["arm"], row["case_id"]) for row in cache["records"]}
        kept = [
            row
            for row in previous.get("records", [])
            if (row["model"], row["arm"], row["case_id"]) not in incoming
        ]
        cache["records"] = kept + cache["records"]
    destination.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"wrote {destination}")


def _pending(cases, model: str) -> set[tuple[str, str]]:
    destination = ROOT / "outputs" / OUTPUT_NAME
    done = set()
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        done = {
            (row["arm"], row["case_id"])
            for row in previous.get("records", [])
            if row.get("model") == model and row.get("raw_text")
        }
    needed = set()
    for case in cases:
        for arm in (
            "no_retrieval",
            "bm25",
            "qwen_embedding",
            "oracle_passages",
            *CONTROL_ARMS,
        ):
            if (arm, case.case_id) not in done:
                needed.add((arm, case.case_id))
    return needed


def generate(models: list[str]) -> None:
    if len(models) != 1:
        raise SystemExit("Load one model per process. Repeat the command for the next model.")
    name = models[0]
    if name not in PRIMARY_MODELS:
        raise SystemExit(f"{name} is not a Milestone 6 model")
    from care_trace.evidence.revised_models import DIAGNOSTIC_MODELS, complete_with_model

    cases = milestone6_cases()
    pending = _pending(cases, name)
    if not pending:
        print(f"{name} already has a complete cache")
        return
    rankings = {"bm25": rank_bm25(cases), "qwen_embedding": _embed_rankings(cases)}
    built = prompts(cases, rankings)
    prompt_list, index = _flatten(built, pending)
    print(f"{name} prompts {len(prompt_list)}", flush=True)
    if name == "qwen3-235b-awq":
        produced = _awq(prompt_list)
    else:
        spec = next(item for item in DIAGNOSTIC_MODELS if item["name"] == name)
        produced = complete_with_model(spec, prompt_list, int(spec["max_new_tokens"]))
    completions = {name: {}}
    for (arm, case_id), item in zip(index, produced):
        completions[name].setdefault(arm, {})[case_id] = item
    _merge(cache_from_completions(completions, cases, rankings))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--models", nargs="*", default=[])
    args = parser.parse_args()
    models = list(args.models) or list(PRIMARY_MODELS)
    if any(model not in PRIMARY_MODELS for model in models):
        raise SystemExit("Milestone 6 loads only gpt-oss-120b and qwen3-235b-awq")
    if args.prepare:
        payload = manifest(models)
        destination = ROOT / "outputs" / "milestone6_prompt_manifest.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {destination}")
        print(json.dumps({key: payload[key] for key in ("n_cases", "n_prompts", "models", "arms")}))
        return
    if args.generate:
        generate(models)
        return
    raise SystemExit("Use --prepare, or --generate --models <one model> on one B200.")


if __name__ == "__main__":
    main()
