# CARE-TRACE

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)](https://docs.pytest.org/)
[![Estimators](https://img.shields.io/badge/estimators-AIPW%20%7C%20IPW-6C3483)](#)
[![Benchmarks](https://img.shields.io/badge/benchmarks-synthetic%20%7C%20IHDP-1F7A4D)](#)
[![Models](https://img.shields.io/badge/models-gpt--oss--120B%20%7C%20Qwen3--235B-B9770E)](#)
[![Status](https://img.shields.io/badge/results-frozen-7F8C8D)](#)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**CARE-TRACE** is an AI tool that uses literature-grounded language models to label which covariates to adjust on in observational studies. It helps you check those suggestions on synthetic benchmarks and on longitudinal causal estimators before you rely on them in real analyses. The figure below shows the end-to-end workflow: the clinical question, the longitudinal risk contrast, group-specific checks, and the LLM covariate audit.


The figure below shows the end-to-end workflow: the clinical question, the longitudinal risk contrast, group-specific checks, and the LLM covariate audit.

![Study overview](figures/overview.png)

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

## Run

```powershell
python -m pytest
```

The job scripts are in `scripts/`. Each one reads one file in `configs/`. Set the Slurm account before submit, and point `CARETRACE_PYTHON` at the environment that has the pinned torch build.

## Layout

| Path | Role |
| --- | --- |
| `src/care_trace/` | Estimators, simulations, retrieval, and runners |
| `tests/` | Synthetic checks |
| `configs/` | Settings used by the job scripts |
| `scripts/` | One-GPU job scripts |

## License

This project is released under the [MIT License](LICENSE).
