#!/bin/bash
# Small Qwen3-8B smoke test. One B200.
# Run this and read the log before scripts/yale_milestone4.sbatch.
# Pass your cluster account at submit time, or edit YOUR_ACCOUNT. One GPU.

#SBATCH --job-name=care-trace-m4-smoke
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu_b200
#SBATCH --gpus=b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
python -m care_trace.run_milestone4_extended --config configs/milestone4_qwen_smoke.json
cp outputs/milestone4_qwen_smoke.json outputs/milestone4_qwen_smoke_first.json
python -m care_trace.run_milestone4_extended --config configs/milestone4_qwen_smoke.json
python - <<'PY'
import json
from pathlib import Path

first = json.loads(Path("outputs/milestone4_qwen_smoke_first.json").read_text(encoding="utf-8"))
second = json.loads(Path("outputs/milestone4_qwen_smoke.json").read_text(encoding="utf-8"))
if first["classification"] != second["classification"]:
    raise SystemExit("the second smoke run did not reproduce the classifications")
arms = set(second["summary"]["mixed"]["500"])
required = {
    "llm_no_retrieval",
    "llm_bm25",
    "llm_qwen_embedding",
    "llm_oracle_passages",
    "llm_shuffled",
    "llm_irrelevant",
    "llm_incorrect",
    "pretreatment",
    "prediction_pretreatment",
}
missing = required - arms
if missing:
    raise SystemExit(f"smoke is missing arms: {sorted(missing)}")
cache = list(Path("outputs/milestone4_llm_cache").glob("heldout_mixed_llm_*.json"))
if len(cache) < 7:
    raise SystemExit(f"expected at least 7 cached decision files, found {len(cache)}")
print("smoke checks passed")
PY
