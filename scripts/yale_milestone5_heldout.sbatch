#!/bin/bash
# Held-out role labels for one model on one B200.
# Set CARETRACE_MODEL to gpt-oss-120b or qwen3-235b-awq.
# Does not fit treatment effects and does not read All of Us data.

#SBATCH --job-name=care-trace-m5
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu_devel
#SBATCH --gpus=b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=06:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load cuda || module load CUDA
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PWD/.cache}"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" outputs
PY="${CARETRACE_PYTHON:-python}"
"$PY" -m care_trace.run_milestone5_heldout_llm --generate --models "${CARETRACE_MODEL:-gpt-oss-120b}"
