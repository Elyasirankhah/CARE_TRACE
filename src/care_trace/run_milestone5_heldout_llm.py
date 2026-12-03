"""Build held-out prompts for one B200. Fitting stays in run_milestone5.

GPT-OSS-120B and Qwen3-235B AWQ are the primary models. The other four
completed models are optional. Decisions are cached once per model, arm, and
case. Simulation replications then reuse that cache. This does not edit prompts
and does not choose a model from a treatment-effect error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from care_trace.evidence.revised_cases import heldout_cases
from care_trace.evidence.revised_controls import control_passages
from care_trace.evidence.revised_policy import finalize, no_retrieval_prompt, parse_completion, retrieval_prompt
from care_trace.evidence.revised_simulation import GRAPHS
from care_trace.run_milestone4_diagnostic import prompts_for, rank_bm25, supplied_ids

ROOT = Path(__file__).resolve().parents[2]
PRIMARY_MODELS = ("gpt-oss-120b", "qwen3-235b-awq")
SECONDARY_MODELS = ("qwen3-8b", "llama-3.3-70b", "qwen3-32b", "deepseek-r1-qwen-32b")
CONTROL_ARMS = ("irrelevant", "shuffled", "incorrect", "insufficient", "conflicting")
OUTPUT_NAME = "milestone5_heldout_decisions.json"

QWEN_DECODING = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "seed": 0,
    "max_model_len": 8192,
    "reasoning_cap": 4096,
    "repeated_inference": False,
    "aggregation": "one cached completion per model, arm, and case",
}


def graph_cases() -> dict[str, list]:
    cases = {case.case_id: case for case in heldout_cases()}
    groups = {
        "arrival_clock": [cases[f"h{i:02d}"] for i in range(1, 7)],
        "face_sheet_clock": [cases[f"h{i:02d}"] for i in range(7, 11)],
    }
    groups["arrival_leak"] = list(groups["arrival_clock"])
    return groups


def prompts(cases, rankings: dict | None = None) -> dict[str, dict[str, str]]:
    rankings = {"bm25": rank_bm25(cases), "qwen_embedding": {}, **(rankings or {})}
    library = {passage.passage_id: passage for case in cases for passage in case.passages}
    built = {}
    controls = {mode: control_passages(cases, mode, seed=0) for mode in CONTROL_ARMS}
    for case in cases:
        standard = prompts_for(case, rankings, library)
        built[case.case_id] = dict(standard)
        for mode, shown in controls.items():
            built[case.case_id][mode] = retrieval_prompt(case, shown[case.case_id])
        built[case.case_id]["no_retrieval"] = no_retrieval_prompt(case)
    return built


def supplied(cases, rankings: dict | None = None) -> dict[str, dict[str, set[str]]]:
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
    """completions[model][arm][case_id] = {text, truncated}."""
    supply = supplied(cases, rankings)
    records = []
    sets: dict[str, dict[str, list[str]]] = {graph: {} for graph in GRAPHS}
    grouped = graph_cases()
    for model, arms in completions.items():
        for arm, by_case in arms.items():
            selected = []
            for case in cases:
                if case.case_id not in by_case:
                    continue
                payload = by_case[case.case_id]
                parsed = parse_completion(payload["text"], bool(payload["truncated"]))
                record = finalize(case, arm, parsed, supply[case.case_id][arm])
                row = {
                    "model": model,
                    "case_id": case.case_id,
                    "arm": arm,
                    "raw_text": record.raw_text,
                    "json_valid": record.json_valid,
                    "truncated": record.truncated,
                    "generated_role": record.generated_role,
                    "final_adjustment": record.final_adjustment,
                    "rejection": record.rejection,
                }
                records.append(row)
                if record.final_adjustment == "adjust":
                    selected.append(case.case_id)
            for graph, members in grouped.items():
                member_ids = {case.case_id for case in members}
                names = ["age", "sex"] + [case_id for case_id in selected if case_id in member_ids]
                sets[graph][f"{model}__{arm}"] = names
    return {
        "protocol": "revised-heldout-v1",
        "repeated_inference": False,
        "aggregation": QWEN_DECODING["aggregation"],
        "qwen_decoding": QWEN_DECODING,
        "primary_models": list(PRIMARY_MODELS),
        "adjustment_sets": sets,
        "records": records,
        "model_ranking_by_ate": False,
    }


def manifest(models: list[str]) -> dict:
    cases = heldout_cases()
    built = prompts(cases)
    arms = sorted({arm for case in built.values() for arm in case})
    return {
        "n_cases": len(cases),
        "arms": arms,
        "models": models,
        "n_prompts": len(cases) * len(arms) * len(models),
        "qwen_embedding_rankings": "filled when the embedding model loads; BM25 is ready",
        "repeated_inference": False,
        "one_b200": True,
    }


def _flatten(built: dict) -> tuple[list[str], list[tuple[str, str]]]:
    prompts_out = []
    index = []
    for case_id, arms in built.items():
        for arm, text in arms.items():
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


def _awq(prompt_list: list[str]) -> list[dict]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_id = "QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    def chat(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    chats = [chat(prompt) for prompt in prompt_list]
    longest = max(len(tokenizer(item, add_special_tokens=False)["input_ids"]) for item in chats)
    reasoning = min(QWEN_DECODING["reasoning_cap"], QWEN_DECODING["max_model_len"] - longest - 32)
    if reasoning < 1024:
        raise SystemExit("The longest held-out prompt leaves fewer than 1024 reasoning tokens.")
    engine = LLM(
        model=model_id,
        tensor_parallel_size=1,
        max_model_len=QWEN_DECODING["max_model_len"],
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    params = SamplingParams(
        temperature=QWEN_DECODING["temperature"],
        top_p=QWEN_DECODING["top_p"],
        top_k=QWEN_DECODING["top_k"],
        max_tokens=reasoning,
        seed=QWEN_DECODING["seed"],
    )
    generated = engine.generate(chats, params)
    return [
        {"text": item.outputs[0].text, "truncated": item.outputs[0].finish_reason == "length"}
        for item in generated
    ]


def _merge(cache: dict) -> None:
    destination = ROOT / "outputs" / OUTPUT_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        models = {row["model"] for row in cache["records"]}
        kept = [row for row in previous.get("records", []) if row["model"] not in models]
        cache["records"] = kept + cache["records"]
        for graph, arms in previous.get("adjustment_sets", {}).items():
            current = cache["adjustment_sets"].setdefault(graph, {})
            for name, columns in arms.items():
                if name.split("__", 1)[0] not in models:
                    current.setdefault(name, columns)
    destination.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"wrote {destination}")


def generate(models: list[str]) -> None:
    """One model at a time. The cache is rewritten after that model finishes."""
    if len(models) != 1:
        raise SystemExit("Load one model per process. Repeat the command for the next model.")
    from care_trace.evidence.revised_models import DIAGNOSTIC_MODELS, complete_with_model

    cases = heldout_cases()
    rankings = {"bm25": rank_bm25(cases), "qwen_embedding": _embed_rankings(cases)}
    built = prompts(cases, rankings)
    prompt_list, index = _flatten(built)
    name = models[0]
    if name == "qwen3-235b-awq":
        produced = _awq(prompt_list)
    else:
        spec = next(item for item in DIAGNOSTIC_MODELS if item["name"] == name)
        produced = complete_with_model(spec, prompt_list, int(spec.get("max_new_tokens", 800)))
    completions = {name: {}}
    for (arm, case_id), item in zip(index, produced):
        completions[name].setdefault(arm, {})[case_id] = item
    _merge(cache_from_completions(completions, cases, rankings))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--models", nargs="*", default=list(PRIMARY_MODELS))
    parser.add_argument("--include-secondary", action="store_true")
    args = parser.parse_args()
    models = list(args.models)
    if args.include_secondary:
        models.extend(SECONDARY_MODELS)
    if args.prepare:
        payload = manifest(models)
        destination = ROOT / "outputs" / "milestone5_heldout_prompt_manifest.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {destination}")
        print(json.dumps(payload))
        return
    if args.generate:
        generate(models)
        return
    raise SystemExit("Use --prepare to write the prompt manifest, or --generate --models <one model> on one B200.")


if __name__ == "__main__":
    main()
