#!/bin/bash
# Milestone 4 language-model job.
# Submit scripts/yale_milestone4_smoke.sbatch first and read that log.
# One B200 is enough for Qwen3-8B in bf16 plus the 0.6B embedding model.
# Do not ask for all four GPUs.
# Pass your cluster account at submit time, or edit YOUR_ACCOUNT.

#SBATCH --job-name=care-trace-m4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu_b200
#SBATCH --gpus=b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
python -m care_trace.run_milestone4_extended --config configs/milestone4_qwen_extended.json
