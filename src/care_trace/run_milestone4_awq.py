"""One-B200 diagnostic for the 4-bit Qwen3-235B thinking checkpoint.

Uses vLLM with tensor parallelism of 1. Refuses to start when the GPU, the
scratch disk, or the remaining job time cannot hold the download and the run.
Does not overwrite the earlier diagnostic files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from care_trace.evidence.revised_cases import development_cases, heldout_cases, leakage_hits
from care_trace.evidence.revised_policy import finalize, parse_completion, record_to_dict
from care_trace.evidence.revised_score import retrieval_summary, summarize_records
from care_trace.run_milestone4_diagnostic import (
    ARMS,
    _records_from_rows,
    prompts_for,
    rank_bm25,
    rank_embeddings,
    supplied_ids,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ"
OUTPUT_NAME = "milestone4_diagnostic_qwen235_awq_results.json"
SMOKE_NAME = "milestone4_diagnostic_qwen235_awq_smoke.json"
MIN_FREE_DISK_GB = 140
MIN_GPU_GIB = 170
MIN_MINUTES_FULL = 90
CONTEXT_LIMIT = 8192
REASONING_CAP = 4096


def _gpu_gib() -> float:
    import torch

    return torch.cuda.get_device_properties(0).total_memory / 1024**3


def _minutes_left() -> int | None:
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    result = subprocess.run(
        ["squeue", "-j", job, "-h", "-o", "%L"],
        check=False,
        capture_output=True,
        text=True,
    )
    text = result.stdout.strip()
    if not text or "-" in text:
        return None
    parts = [int(piece) for piece in text.split(":")]
    if len(parts) == 3:
        hours, minutes, _seconds = parts
        return hours * 60 + minutes
    if len(parts) == 2:
        minutes, _seconds = parts
        return minutes
    return None


def preflight(full_run: bool) -> None:
    if not shutil.which("nvidia-smi"):
        raise SystemExit("nvidia-smi is missing. Skip the 235B model.")
    free_gb = shutil.disk_usage(os.environ.get("HF_HOME", str(Path.home()))).free / 1024**3
    gpu = _gpu_gib()
    left = _minutes_left()
    print(f"free_disk_gb={free_gb:.0f} gpu_gib={gpu:.0f} minutes_left={left}")
    if free_gb < MIN_FREE_DISK_GB:
        raise SystemExit(f"Need {MIN_FREE_DISK_GB} GB free for the AWQ checkpoint. Skip it.")
    if gpu < MIN_GPU_GIB:
        raise SystemExit(f"This GPU reports {gpu:.0f} GiB. The AWQ checkpoint needs one B200. Skip it.")
    if full_run and left is not None and left < MIN_MINUTES_FULL:
        raise SystemExit(f"Only {left} minutes remain. Skip the full 235B run.")


def _revision_and_quantization() -> tuple[str, str]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(MODEL_ID)
    config = {}
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(MODEL_ID, "config.json")
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        config = {"quantization_error": str(exc)}
    method = config.get("quantization_config", {}).get("quant_method", "awq")
    return str(info.sha), str(method)


def _chat(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _jobs():
    from care_trace.evidence.retrieve import QwenEmbedding
    from care_trace.run_milestone4_diagnostic import corpus_passages, passage_library

    cases = development_cases()
    hits = leakage_hits(cases) + leakage_hits(heldout_cases())
    if hits:
        raise SystemExit(f"model-facing text contains a role token: {hits[:5]}")
    rankings = {"bm25": rank_bm25(cases)}
    texts = [passage.text for passage in corpus_passages(cases)]
    queries = [case.query() for case in cases]
    embedder = QwenEmbedding(model_name="Qwen/Qwen3-Embedding-0.6B", device="cuda")
    rankings["qwen_embedding"] = rank_embeddings(cases, embedder.embed(texts), embedder.embed(queries))
    del embedder
    library = passage_library(cases)
    rows = []
    for case in cases:
        built = prompts_for(case, rankings, library)
        for arm in ARMS:
            rows.append((case, arm, built[arm]))
    return cases, rankings, rows


def _load_engine(max_model_len: int):
    try:
        from vllm import LLM, SamplingParams
    except Exception as exc:
        raise SystemExit(f"vLLM is not usable ({exc}). Skip the 235B model.") from exc
    engine = LLM(
        model=MODEL_ID,
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    return engine, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    preflight(full_run=not args.smoke)
    revision, quantization = _revision_and_quantization()
    if quantization.lower() not in {"awq", "awq_marlin"}:
        raise SystemExit(f"Checkpoint quantization is {quantization}, not AWQ. Skip it.")
    cases, rankings, rows = _jobs()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    chats = [_chat(tokenizer, prompt) for _case, _arm, prompt in rows]
    lengths = [len(tokenizer(chat, add_special_tokens=False)["input_ids"]) for chat in chats]
    longest = max(lengths)
    reasoning = min(REASONING_CAP, CONTEXT_LIMIT - longest - 32)
    print(f"longest_prompt_tokens={longest} reasoning_cap={reasoning} revision={revision} quantization={quantization}")
    if reasoning < 1024:
        raise SystemExit("The longest prompt does not leave 1024 reasoning tokens inside 8192. Skip it.")
    engine, sampling_cls = _load_engine(CONTEXT_LIMIT)
    params = sampling_cls(temperature=0.6, top_p=0.95, top_k=20, max_tokens=reasoning, seed=0)
    if args.smoke:
        result = engine.generate([chats[0]], params)[0]
        text = result.outputs[0].text
        out = ROOT / "outputs" / SMOKE_NAME
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "model_id": MODEL_ID,
                    "revision": revision,
                    "quantization": quantization,
                    "max_model_len": CONTEXT_LIMIT,
                    "reasoning_cap": reasoning,
                    "truncated": result.outputs[0].finish_reason == "length",
                    "text": text,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out}")
        return
    generated = engine.generate(chats, params)
    records = []
    for (case, arm, _prompt), completion in zip(rows, generated):
        piece = completion.outputs[0]
        truncated = piece.finish_reason == "length"
        parsed = parse_completion(piece.text, truncated)
        row = record_to_dict(finalize(case, arm, parsed, supplied_ids(case, arm, rankings)))
        row["model"] = "qwen3-235b-awq"
        row["new_tokens"] = len(piece.token_ids)
        row["finish_reason"] = piece.finish_reason
        records.append(row)
    summaries = {}
    for arm in ARMS:
        chosen = [row for row in records if row["arm"] == arm]
        summaries[arm] = summarize_records(_records_from_rows(chosen), cases)
    payload = {
        "protocol": "revised-diagnostic-v1",
        "model_id": MODEL_ID,
        "revision": revision,
        "quantization": quantization,
        "tensor_parallel_size": 1,
        "max_model_len": CONTEXT_LIMIT,
        "reasoning_cap": reasoning,
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 0},
        "retrieval": {
            "bm25": retrieval_summary(rankings["bm25"], cases),
            "qwen_embedding": retrieval_summary(rankings["qwen_embedding"], cases),
        },
        "summaries": {"qwen3-235b-awq": summaries},
        "records": records,
    }
    out = ROOT / "outputs" / OUTPUT_NAME
    if out.name in {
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
    }:
        raise SystemExit(f"refusing to overwrite {out.name}")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
