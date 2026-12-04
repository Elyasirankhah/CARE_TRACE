# CARE-TRACE

Audit a literature-grounded covariate decision before anyone treats the include list as an adjustment set.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/caretrace)](https://pypi.org/project/caretrace/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

CARE-TRACE retrieves passages, applies the study's include / exclude / unresolved rule, and scores a decision on synthetic data where the effect is known. A completed include can be the wrong include. The package does not certify a causal adjustment, and it does not recommend a treatment.

![CARE-TRACE workflow](figures/caretrace-flowchart.png)

```bash
pip install caretrace
caretrace demo
```

Package: https://pypi.org/project/caretrace/

`caretrace demo` builds two synthetic passages, labels one cited record and one citation that was not shown, and fits a cross-validated augmented inverse-probability estimate on a synthetic draw. Nothing in that command reads a patient file or calls an external model.

From a clone of this repository:

```bash
pip install -e .
```

## What the package does

| Piece | Where |
| --- | --- |
| BM25, top 3, identifier bonus off | `care_trace.audit.bm25_hits` |
| Embedding scores as a dot product of L2-normalized vectors | `care_trace.audit.embedding_hits` |
| Include, exclude, or unresolved | `care_trace.audit.label_decision` |
| Baseline report, with non-baseline covariates removed | `care_trace.audit.covariate_report` |
| Synthetic effect and cross-fit AIPW | `care_trace.designs`, `care_trace.aipw` |
| Worked example | `examples/synthetic_audit.py` |

```python
from care_trace.audit import label_decision

label_decision(
    {
        "truncated": False,
        "json_valid": True,
        "generated_role": "confounder",
        "final_adjustment": "adjust",
        "generated_citations": ["age:relevant"],
        "known_timing": "baseline",
    },
    shown_ids={"age:relevant"},
    arm="bm25",
)
```

That call returns `"include"`. The same record with a citation that was not shown returns `"unresolved"`. `covariate_report` always sets `validated_causal_estimate` to false.

Local embedding models and FAISS are optional:

```bash
pip install "caretrace[local]"
```

The base install uses the hashing embedder in the demo. That embedder is a deterministic stand-in. The study embedding was `Qwen/Qwen3-Embedding-0.6B`.

## What stays out of this install

The All of Us reproduction is the cohort notebook and the job scripts in `scripts/`. Those scripts are not installed by `pip`. Do not put participant-level rows, clinical JSON from the workbench, or an API key in this repository. Do not send participant text to an external model API.

`requirements.txt` is the pinned research environment, including torch. The installable package does not require torch.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/test_audit.py
```

## Citation

Cite the software repository:

https://github.com/Elyasirankhah/CARE_TRACE
