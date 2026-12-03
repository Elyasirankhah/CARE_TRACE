"""Run one clinical model on the stored prompts.

This command does not draw a synthetic graph and does not open a participant file.
It loads one model. Run it on a machine that already holds that model's weights,
and only when that GPU is free. The laptop RTX 3050 cannot hold these models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from care_trace.clinical.prepare import PRIMARY_MODEL, SECONDARY_MODEL, sets_from_raw
from care_trace.run_clinical import refuse_participant_access

ROOT = Path(__file__).resolve().parents[2]
MODELS = (PRIMARY_MODEL, SECONDARY_MODEL)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--read-all-of-us", action="store_true")
    args = parser.parse_args()
    if args.read_all_of_us:
        refuse_participant_access("All of Us participant table")
    output_dir = ROOT / "outputs"
    manifest = json.loads((output_dir / "clinical_prompt_manifest.json").read_text(encoding="utf-8"))
    prompts = [row for row in manifest["prompts"] if row["model"] == args.model]
    if not prompts:
        raise SystemExit(f"No stored prompts for {args.model}")
    cache_path = output_dir / "clinical_decisions.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {"records": []}
    done = {(row["model"], row["arm"], row["feature_id"]) for row in cache["records"] if row.get("raw_text")}
    pending = [row for row in prompts if (row["model"], row["arm"], row["feature_id"]) not in done]
    if not pending:
        print(f"{args.model} already has {len(prompts)} stored responses")
        return
    completions = _complete(args.model, [row["prompt"] for row in pending])
    if len(completions) != len(pending):
        raise RuntimeError("The model returned a different number of responses than prompts")
    for row, completion in zip(pending, completions):
        cache["records"].append(
            {
                "model": row["model"],
                "arm": row["arm"],
                "feature_id": row["feature_id"],
                "shown_passage_ids": row["shown_passage_ids"],
                "raw_text": completion["text"],
                "truncated": bool(completion.get("truncated")),
            }
        )
    cache["protocol"] = "clinical-application-v1"
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    labeled = sets_from_raw(cache["records"])
    (output_dir / "clinical_decision_labels.json").write_text(json.dumps(labeled), encoding="utf-8")
    print(f"wrote {len(cache['records'])} clinical responses")


def _complete(model: str, prompts: list[str]) -> list[dict]:
    if model == PRIMARY_MODEL:
        from care_trace.evidence.revised_models import DIAGNOSTIC_MODELS, complete_with_model

        spec = next(row for row in DIAGNOSTIC_MODELS if row["name"] == model)
        return complete_with_model(spec, prompts, max_new_tokens=800)
    from care_trace.run_milestone5_heldout_llm import _awq

    return _awq(prompts)


if __name__ == "__main__":
    main()
