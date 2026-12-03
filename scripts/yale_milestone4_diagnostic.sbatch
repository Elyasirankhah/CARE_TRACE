#!/bin/bash
# Three-model diagnostic on the new development cases.
# One B200. Models load one at a time.
# This is not the held-out treatment-effect job.

#SBATCH --job-name=care-trace-diag
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu_b200
#SBATCH --gpus=b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=08:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PWD/.cache}"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" outputs
PY="${CARETRACE_PYTHON:-python}"
"$PY" -m care_trace.run_milestone4_diagnostic --config configs/milestone4_diagnostic.json
