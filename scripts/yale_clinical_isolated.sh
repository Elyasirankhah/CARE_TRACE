#!/bin/bash
# Isolated environments for the clinical steps that are still waiting.
# Do not run this while another job is using the GPU or venv_caretrace.
# Do not pip install into venv_caretrace.
# Do not open an All of Us participant file on this machine.
set -euo pipefail
ROOT="${CARETRACE_ROOT:-$PWD}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/src"

# Embedding does not need a GPU. Its packages stay out of the model environments.
python -m venv "$ROOT/venv_embed"
# shellcheck disable=SC1091
source "$ROOT/venv_embed/bin/activate"
python -m pip install --upgrade pip
python -m pip install "sentence-transformers"
python - <<'PY'
import huggingface_hub
import sentence_transformers
import transformers
print("embed", transformers.__version__, huggingface_hub.__version__)
PY
deactivate

echo "Embedding environment is ready. Rank the copied literature file with:"
echo "source $ROOT/venv_embed/bin/activate"
echo "cd $ROOT && python -m care_trace.run_clinical --embed"
echo "Then run gpt-oss-120b and Qwen3-235B one at a time, in their own environments, only after the GPU is free."
echo "python -m care_trace.run_clinical_llm --model gpt-oss-120b"
echo "python -m care_trace.run_clinical_llm --model qwen3-235b-awq"
