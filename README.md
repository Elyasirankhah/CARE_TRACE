# CARE-TRACE

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)](https://docs.pytest.org/)
[![Estimators](https://img.shields.io/badge/estimators-AIPW%20%7C%20IPW-6C3483)](#)
[![Benchmarks](https://img.shields.io/badge/benchmarks-synthetic%20%7C%20IHDP-1F7A4D)](#)
[![Models](https://img.shields.io/badge/models-gpt--oss--120B%20%7C%20Qwen3--235B-B9770E)](#)
[![Status](https://img.shields.io/badge/results-frozen-7F8C8D)](#)

Evidence-grounded covariate decisions and the estimators that score them. The source, configs, tests, cluster scripts, and stored synthetic result files needed to rerun or rescore the benchmarks are in this repository.

![Study overview](figures/overview.png)

![Overall and group contrasts](figures/contrasts.png)

Participant-level records are not included. Model weights are not included. `outputs/milestone6_llm.json` is omitted because it is larger than the file limit; rescore it from `outputs/milestone6_decisions.json`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

## Tests

```powershell
python -m pytest
```

## CPU benchmarks

Milestone 1 downloads the public IHDP replications into `data/` and writes `outputs/milestone1_results.json`.

```powershell
python -m care_trace.run_milestone1
python -m care_trace.run_milestone2
python -m care_trace.run_milestone4 --config configs/milestone4.json
python -m care_trace.run_milestone4_extended --config configs/milestone4_extended.json
python -m care_trace.run_milestone5
python -m care_trace.run_milestone6
```

Configs for each run are in `configs/`. Written summaries are in `reports/`.

## Stored model decisions

The language-model completions are already in `outputs/`. Rescore the Milestone 6 families from that cache without loading a model:

```powershell
python -m care_trace.run_milestone6 --config configs/milestone6_llm.json
```

That writes `outputs/milestone6_llm.json`, which is left out of the repository because the file exceeds the host size limit.

Generating new completions loads one model at a time. gpt-oss-120B stays greedy with at most 800 new tokens. Qwen3-235B-AWQ stays at temperature 0.6, top-p 0.95, top-k 20, seed 0, context 8192, and a 4096-token reasoning cap.

```powershell
$env:HF_HOME = "$PWD\.cache\huggingface"
python -m care_trace.run_milestone6_llm --generate --models gpt-oss-120b
python -m care_trace.run_milestone6_llm --generate --models qwen3-235b-awq
python -m care_trace.run_milestone5_heldout_llm --generate --models gpt-oss-120b
python -m care_trace.run_clinical_llm --model gpt-oss-120b
python -m care_trace.run_clinical_llm --model qwen3-235b-awq
```

Cluster entry points are in `scripts/`. Set the Slurm account before submit, and point `CARETRACE_PYTHON` at the environment that has the pinned torch build.

## Layout

| Path | Role |
| --- | --- |
| `src/care_trace/` | Estimators, simulations, retrieval, and runners |
| `tests/` | Synthetic checks |
| `configs/` | Frozen run settings |
| `outputs/` | Stored decisions and scores |
| `scripts/` | One-GPU job scripts |
| `reports/` | What each run wrote |
| `docs/` | Design notes and the execution order |
