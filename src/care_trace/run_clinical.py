"""Prepare the clinical literature cache and the unfitted analysis plan.

This command does not draw a synthetic graph, does not load GPT-OSS-120B or
Qwen3-235B, and does not open a participant-level All of Us file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from care_trace.clinical.features import clinical_features
from care_trace.clinical.prepare import adjustment_catalog, analysis_plan, passages_from_records, prompt_manifest, rank_bm25
from care_trace.clinical.pubmed import fetch_literature, write_literature

ROOT = Path(__file__).resolve().parents[2]
PROTECTED_PREFIXES = ("milestone4_", "milestone5_", "milestone6_")


def run_literature(retmax: int = 12) -> dict:
    literature = fetch_literature(retmax=retmax)
    passages = passages_from_records(literature["records"])
    features = clinical_features()
    rankings = {"bm25": rank_bm25(features, passages), "qwen_embedding": {}}
    literature["retrieval"] = {
        "bm25_top_k": 3,
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_status": "pending_on_the_machine_that_holds_the_embedding_weights",
        "rankings": rankings,
    }
    plan = analysis_plan(rankings)
    manifest = prompt_manifest(passages, rankings)
    return {"literature": literature, "plan": plan, "manifest": manifest}


def add_embedding_rankings(literature: dict) -> dict:
    """Rank the stored abstracts with Qwen3-Embedding-0.6B. Does not load a 120B model."""
    from care_trace.evidence.retrieve import QwenEmbedding

    passages = passages_from_records(literature["records"])
    if not passages:
        raise RuntimeError("No PubMed abstracts are available to embed")
    embedder = QwenEmbedding(device="cpu")
    try:
        matrix = embedder.embed([passage.text for passage in passages])
    except ImportError as exc:
        raise RuntimeError(
            "Qwen3-Embedding-0.6B did not load in this Python environment. "
            "BM25 rankings stay in outputs/clinical_literature.json. "
            "Run --embed in the environment where transformers and huggingface-hub agree."
        ) from exc
    features = clinical_features()
    queries = embedder.embed([_feature_query(feature) for feature in features])
    scores = queries @ matrix.T
    rankings = {}
    for row, feature in enumerate(features):
        order = scores[row].argsort()[::-1][:3]
        rankings[feature.feature_id] = [passages[int(index)].passage_id for index in order]
    literature.setdefault("retrieval", {})
    literature["retrieval"]["embedding_status"] = "qwen3-embedding-0.6b"
    literature["retrieval"].setdefault("rankings", {})
    literature["retrieval"]["rankings"]["qwen_embedding"] = rankings
    return literature


def write_outputs(payload: dict, output_dir: Path) -> None:
    _refuse_protected(output_dir / "clinical_literature.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_literature(output_dir / "clinical_literature.json", payload["literature"])
    (output_dir / "clinical_plan.json").write_text(json.dumps(payload["plan"]), encoding="utf-8")
    (output_dir / "clinical_prompt_manifest.json").write_text(json.dumps(payload["manifest"]), encoding="utf-8")
    (output_dir / "clinical_adjustment_sets.json").write_text(json.dumps(adjustment_catalog()), encoding="utf-8")


def refuse_participant_access(path: str) -> None:
    raise RuntimeError(
        f"Refusing to open {path}. Participant-level All of Us data stays in its authorized environment."
    )


def _feature_query(feature) -> str:
    return (
        f"{feature.display_name}. {feature.description} "
        "Early rehabilitation after traumatic brain injury, 30-day readmission or death."
    )


def _refuse_protected(path: Path) -> None:
    if path.name.startswith(PROTECTED_PREFIXES):
        raise RuntimeError(f"Refusing to write {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--literature", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--retmax", type=int, default=12)
    parser.add_argument("--read-all-of-us", action="store_true")
    args = parser.parse_args()
    if args.read_all_of_us:
        refuse_participant_access("All of Us participant table")
    output_dir = ROOT / "outputs"
    if args.refresh and not args.literature:
        literature_path = output_dir / "clinical_literature.json"
        literature = json.loads(literature_path.read_text(encoding="utf-8"))
        passages = passages_from_records(literature["records"])
        rankings = literature.get("retrieval", {}).get("rankings", {})
        rankings.setdefault("bm25", rank_bm25(clinical_features(), passages))
        rankings.setdefault("qwen_embedding", {})
        literature.setdefault("retrieval", {})["rankings"] = rankings
        payload = {
            "literature": literature,
            "plan": analysis_plan(rankings),
            "manifest": prompt_manifest(passages, rankings),
        }
        write_outputs(payload, output_dir)
        print(f"refreshed clinical plan prompts {payload['manifest']['n_prompts']}")
        return
    if args.embed and not args.literature:
        literature_path = output_dir / "clinical_literature.json"
        literature = json.loads(literature_path.read_text(encoding="utf-8"))
        literature = add_embedding_rankings(literature)
        passages = passages_from_records(literature["records"])
        rankings = literature["retrieval"]["rankings"]
        payload = {
            "literature": literature,
            "plan": analysis_plan(rankings),
            "manifest": prompt_manifest(passages, rankings),
        }
        write_outputs(payload, output_dir)
        print(f"embedding rankings written for {len(clinical_features())} features")
        return
    if not args.literature:
        raise SystemExit("Pass --literature to retrieve PubMed abstracts.")
    payload = run_literature(retmax=args.retmax)
    if args.embed:
        payload["literature"] = add_embedding_rankings(payload["literature"])
        rankings = payload["literature"]["retrieval"]["rankings"]
        passages = passages_from_records(payload["literature"]["records"])
        payload["plan"] = analysis_plan(rankings)
        payload["manifest"] = prompt_manifest(passages, rankings)
    write_outputs(payload, output_dir)
    literature = payload["literature"]
    print(
        f"wrote clinical literature records {len(literature['records'])} "
        f"prompts {payload['manifest']['n_prompts']}"
    )


if __name__ == "__main__":
    main()
