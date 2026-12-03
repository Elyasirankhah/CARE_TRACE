"""Milestone 2: arms C, D, and R against A and B. Device stays CPU unless configured."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from care_trace.arms import ARMS, fit_arm
from care_trace.designs import confounding_clinical, noise_extra, paired_mae_contrast, summarize_arm
from care_trace.ihdp import CLINICAL_NAMES, DEMOGRAPHIC_NAMES, column_index, load_replication

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "milestone2.json"
OUTPUT_PATH = ROOT / "outputs" / "milestone2_results.json"


def _representation(config: dict) -> dict:
    encoder = dict(config["encoder"])
    encoder["device"] = config["device"]
    encoder["pca_variance"] = config["pca_variance"]
    return encoder


def _rows_for_draw(draw, seed: int, config: dict, representation: dict) -> tuple[list[dict], dict]:
    rows = []
    losses = {}
    for arm in ARMS:
        fit, loss = fit_arm(
            draw.demographic,
            draw.extra,
            draw.treatment,
            draw.outcome,
            arm,
            n_splits=int(config["n_splits"]),
            seed=seed,
            clip=float(config["propensity_clip"]),
            representation=representation,
        )
        rows.append(
            {
                "seed": seed,
                "arm": arm,
                "estimate": fit.estimate,
                "ci_low": fit.ci_low,
                "ci_high": fit.ci_high,
                "truth": draw.ate,
            }
        )
        if loss is not None:
            losses[arm] = loss
    return rows, losses


def _toy_block(config: dict, generator, name: str, representation: dict) -> dict:
    toy = config["toy"]
    rows: list[dict] = []
    encoder_losses: list[float] = []
    started = time.perf_counter()
    for seed in toy["seeds"]:
        draw = generator(n=int(toy["n"]), seed=int(seed), tau=float(toy["tau"]))
        seed_rows, losses = _rows_for_draw(draw, int(seed), config, representation)
        rows.extend(seed_rows)
        if "D" in losses:
            encoder_losses.append(losses["D"])
        print(f"{name} seed {seed} done", flush=True)
    result = {
        "design": name,
        "n": int(toy["n"]),
        "seeds": list(toy["seeds"]),
        "tau": float(toy["tau"]),
        "elapsed_seconds": time.perf_counter() - started,
        "mean_encoder_batch_loss_arm_D": float(np.mean(encoder_losses)) if encoder_losses else None,
        "r_versus_d": paired_mae_contrast(rows, "D", "R"),
        "d_versus_b": paired_mae_contrast(rows, "B", "D"),
    }
    for arm in ARMS:
        result[f"arm_{arm}"] = summarize_arm(rows, arm)
    return result


def _ihdp_block(config: dict, representation: dict) -> dict:
    ihdp = config["ihdp"]
    demo_idx = column_index(DEMOGRAPHIC_NAMES)
    clinical_idx = column_index(CLINICAL_NAMES)
    rows: list[dict] = []
    encoder_losses: list[float] = []
    started = time.perf_counter()
    folder = ROOT / "data" / "ihdp"
    for replication in range(int(ihdp["replication_start"]), int(ihdp["replication_end"]) + 1):
        loaded = load_replication(folder / f"ihdp_npci_{replication}.csv")
        features = loaded["covariates"]
        for arm in ARMS:
            fit, loss = fit_arm(
                features[:, demo_idx],
                features[:, clinical_idx],
                loaded["treatment"],
                loaded["outcome"],
                arm,
                n_splits=int(config["n_splits"]),
                seed=replication,
                clip=float(config["propensity_clip"]),
                representation=representation,
            )
            rows.append(
                {
                    "seed": replication,
                    "arm": arm,
                    "estimate": fit.estimate,
                    "ci_low": fit.ci_low,
                    "ci_high": fit.ci_high,
                    "truth": loaded["ate"],
                }
            )
            if loss is not None and arm == "D":
                encoder_losses.append(loss)
        print(f"ihdp replication {replication} done", flush=True)
    result = {
        "replications": f"{ihdp['replication_start']}-{ihdp['replication_end']}",
        "potential_outcomes_sign_flipped": False,
        "rows_trimmed": 0,
        "elapsed_seconds": time.perf_counter() - started,
        "mean_encoder_batch_loss_arm_D": float(np.mean(encoder_losses)) if encoder_losses else None,
        "r_versus_d": paired_mae_contrast(rows, "D", "R"),
        "d_versus_b": paired_mae_contrast(rows, "B", "D"),
    }
    for arm in ARMS:
        result[f"arm_{arm}"] = summarize_arm(rows, arm)
    return result


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    representation = _representation(config)
    results = {
        "config": "configs/milestone2.json",
        "device": config["device"],
        "estimator": "cross_fit_aipw",
        "interval": "cross_fit_influence_function",
        "units_trimmed": 0,
        "acic": {
            "estimator_run": False,
            "reason": "input_2016 columns are x_1 through x_58, so arms C, D, and R were not formed.",
        },
        "toy_confounding": _toy_block(config, confounding_clinical, "confounding_clinical", representation),
        "toy_noise": _toy_block(config, noise_extra, "noise_extra", representation),
        "ihdp": _ihdp_block(config, representation),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
