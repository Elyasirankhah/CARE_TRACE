"""Consolidate the six completed development diagnostics.

Reads the result files already stored under outputs/. Does not rewrite them
and does not fit a treatment effect.
"""

from __future__ import annotations

import json
from pathlib import Path

from care_trace.evidence.revised_cases import development_cases, should_adjust
from care_trace.evidence.revised_score import primary_role_table

ROOT = Path(__file__).resolve().parents[3]

COMPLETED = (
    {
        "name": "qwen3-8b",
        "file": "milestone4_diagnostic_qwen_results.json",
        "model_id": "Qwen/Qwen3-8B",
        "quantization": "bf16",
        "decoding": "greedy, do_sample false",
        "generation_limit": 800,
        "template": "official Qwen3 chat template, enable_thinking false",
    },
    {
        "name": "llama-3.3-70b",
        "file": "milestone4_diagnostic_llama_results.json",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "quantization": "bf16",
        "decoding": "greedy, do_sample false",
        "generation_limit": 800,
        "template": "official Llama 3 chat template",
    },
    {
        "name": "gpt-oss-120b",
        "file": "milestone4_diagnostic_gpt_results.json",
        "model_id": "openai/gpt-oss-120b",
        "quantization": "native mxfp4, dtype auto, not cast to bf16",
        "decoding": "greedy, do_sample false, reasoning_effort low",
        "generation_limit": 800,
        "template": "official gpt-oss chat template",
    },
    {
        "name": "qwen3-32b",
        "file": "milestone4_diagnostic_qwen3_32b_results.json",
        "model_id": "Qwen/Qwen3-32B",
        "quantization": "bf16",
        "decoding": "greedy, do_sample false",
        "generation_limit": 800,
        "template": "official Qwen3 chat template, enable_thinking false",
    },
    {
        "name": "deepseek-r1-qwen-32b",
        "file": "milestone4_diagnostic_deepseek_r1_results.json",
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "quantization": "bf16",
        "decoding": "greedy, do_sample false",
        "generation_limit": 4096,
        "template": "official template, think block opened, last JSON object parsed",
    },
    {
        "name": "qwen3-235b-awq",
        "file": "milestone4_diagnostic_qwen235_awq_results.json",
        "model_id": "QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ",
        "quantization": "awq",
        "decoding": "temperature 0.6, top_p 0.95, top_k 20, seed 0; greedy is not used",
        "generation_limit": 4096,
        "template": "official Qwen3 chat template, enable_thinking true, context 8192",
    },
)

EXCLUSIONS = {
    "mistral-small-3.2-24b": (
        "mistralai/Mistral-Small-3.2-24B-Instruct-2506 did not load on one B200. "
        "The Pixtral processor required torchvision, the matching torchvision build "
        "still had no preprocessor config, and the tokenizer had no chat template "
        "after the weights loaded. It was skipped because it could not be loaded reliably."
    ),
    "multi_gpu": (
        "Qwen3-235B-A22B-Thinking-2507-FP8, DeepSeek-V4-Flash, and Qwen3.5-397B-A17B-FP8 "
        "needed two to four B200 GPUs. The queue for that allocation was about four days, "
        "and the comparison was limited to one B200. The 4-bit AWQ checkpoint is the "
        "one-GPU run that replaced the FP8 235B plan. Those three models were not started."
    ),
}


def _oracle_misses(records: list[dict], cases) -> list[dict]:
    by_id = {case.case_id: case for case in cases}
    misses = []
    for record in records:
        if record.get("arm") != "oracle_passages":
            continue
        case = by_id[record["case_id"]]
        if not should_adjust(case):
            continue
        if record.get("final_adjustment") == "adjust":
            continue
        misses.append(
            {
                "case_id": case.case_id,
                "display_name": case.display_name,
                "true_role": case.true_role,
                "known_timing": case.known_timing,
                "generated_role": record.get("generated_role"),
                "generated_adjustment": record.get("generated_adjustment"),
                "final_adjustment": record.get("final_adjustment"),
                "json_valid": record.get("json_valid"),
                "truncated": record.get("truncated"),
                "citation_status": record.get("citation_status"),
                "rejection": record.get("rejection"),
            }
        )
    return misses


def audit(output_dir: Path | None = None) -> dict:
    folder = output_dir or (ROOT / "outputs")
    cases = development_cases()
    models = []
    for spec in COMPLETED:
        path = folder / spec["file"]
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("records", [])
        own = [row for row in records if row.get("model", spec["name"]) == spec["name"]]
        if not own and records and "model" not in records[0]:
            own = records
        by_arm = {}
        stored = payload.get("summaries", {}).get(spec["name"], {})
        for arm in ("no_retrieval", "bm25", "qwen_embedding", "oracle_passages"):
            chosen = [row for row in own if row.get("arm") == arm]
            if not chosen:
                continue
            by_arm[arm] = {
                "stored_summary": stored.get(arm, {}),
                "primary": primary_role_table(chosen, cases),
            }
        models.append(
            {
                **spec,
                "source": str(path),
                "bytes": path.stat().st_size,
                "revision": payload.get("revision"),
                "file_quantization": payload.get("quantization"),
                "file_sampling": payload.get("sampling"),
                "file_generation_limit": payload.get("reasoning_cap") or payload.get("max_model_len"),
                "n_records": len(own),
                "raw_responses_retained": all("raw_text" in row for row in own[:5]) if own else False,
                "arms": by_arm,
                "oracle_adjustment_misses": _oracle_misses(own, cases),
            }
        )
    return {
        "protocol": "revised-diagnostic-v1",
        "n_development_cases": len(cases),
        "primary_denominator": "all 40 cases; invalid JSON and truncated outputs count as role failures",
        "archived_macro_f1_denominator": "valid JSON only; a truncated output is included when its JSON parsed",
        "prompts_were_not_edited": True,
        "raw_responses": "left in each source file under records[].raw_text",
        "exclusions": EXCLUSIONS,
        "models": models,
    }


def main() -> None:
    folder = ROOT / "outputs"
    payload = audit(folder)
    destination = folder / "milestone5_development_audit.json"
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {destination}")
    for model in payload["models"]:
        oracle = model["arms"].get("oracle_passages", {}).get("primary", {})
        misses = model["oracle_adjustment_misses"]
        print(
            model["name"],
            "primary_acc",
            round(oracle.get("primary_role_accuracy", float("nan")), 3),
            "primary_f1",
            round(oracle.get("primary_macro_f1", float("nan")), 3),
            "archived_f1",
            round(oracle.get("archived_macro_f1", float("nan")), 3),
            "archived_n",
            oracle.get("n_archived_macro_f1"),
            "oracle_adjustment_misses",
            [(item["case_id"], item["true_role"], item["rejection"]) for item in misses],
        )


if __name__ == "__main__":
    main()
