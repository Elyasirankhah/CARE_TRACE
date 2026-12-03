"""Milestone 1: cross-fit AIPW for arms A and B, without a neural net.

Run from the CARE-TRACE directory:

    python -m care_trace.run_milestone1
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from care_trace.acic import arm_b_is_defined, deidentified_names
from care_trace.aipw import cross_fit_aipw
from care_trace.designs import (
    arm_contrast,
    confounding_clinical,
    noise_extra,
    repeat_arms,
    summarize_arm,
)
from care_trace.ihdp import (
    CLINICAL_NAMES,
    DEMOGRAPHIC_NAMES,
    column_index,
    download_replication,
    load_replication,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "milestone1.json"
DATA_DIR = ROOT / "data"
OUTPUT_PATH = ROOT / "outputs" / "milestone1_results.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _download(url: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size == 0:
        with urlopen(url, timeout=60) as response:
            destination.write_bytes(response.read())
    return _sha256(destination)


def _toy_block(config: dict, generator, name: str) -> dict:
    toy = config["toy"]
    rows = repeat_arms(
        generator,
        seeds=list(toy["seeds"]),
        n=int(toy["n"]),
        n_splits=int(config["n_splits"]),
        clip=float(config["propensity_clip"]),
        tau=float(toy["tau"]),
    )
    return {
        "design": name,
        "n": int(toy["n"]),
        "seeds": list(toy["seeds"]),
        "tau": float(toy["tau"]),
        "contrast": arm_contrast(rows),
        "arm_A": summarize_arm(rows, "A"),
        "arm_B": summarize_arm(rows, "B"),
    }


def _ihdp_block(config: dict) -> dict:
    ihdp = config["ihdp"]
    start = int(ihdp["replication_start"])
    end = int(ihdp["replication_end"])
    template = ihdp["url_template"]
    folder = DATA_DIR / "ihdp"
    demo_idx = column_index(DEMOGRAPHIC_NAMES)
    clinical_idx = column_index(CLINICAL_NAMES)
    arm_b_idx = demo_idx + clinical_idx
    rows: list[dict] = []
    checksums: dict[str, str] = {}
    for replication in range(start, end + 1):
        path = folder / f"ihdp_npci_{replication}.csv"
        url = template.format(replication=replication)
        if not path.exists() or path.stat().st_size == 0:
            download_replication(url, path)
        checksums[path.name] = _sha256(path)
        loaded = load_replication(path)
        features = loaded["covariates"]
        blocks = {
            "A": features[:, demo_idx],
            "B": features[:, arm_b_idx],
        }
        for arm, matrix in blocks.items():
            fit = cross_fit_aipw(
                matrix,
                loaded["treatment"],
                loaded["outcome"],
                n_splits=int(config["n_splits"]),
                seed=replication,
                clip=float(config["propensity_clip"]),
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
    return {
        "source": template,
        "replications": f"{start}-{end}",
        "replication_note": ihdp.get(
            "replication_note",
            "Replication range is the range declared in the config.",
        ),
        "rows_trimmed": 0,
        "potential_outcomes_sign_flipped": False,
        "demographic_names": list(DEMOGRAPHIC_NAMES),
        "clinical_names": list(CLINICAL_NAMES),
        "sha256_replication_1": checksums["ihdp_npci_1.csv"],
        "n_files": len(checksums),
        "contrast": arm_contrast(rows),
        "arm_A": summarize_arm(rows, "A"),
        "arm_B": summarize_arm(rows, "B"),
        "treatment_prevalence_replication_1": float(
            load_replication(folder / "ihdp_npci_1.csv")["treatment"].mean()
        ),
    }


def _rscript() -> Path:
    candidates = sorted(Path(r"C:\Program Files\R").glob(r"R-*\bin\Rscript.exe"))
    if not candidates:
        raise FileNotFoundError("Rscript was not found under C:\\Program Files\\R")
    return candidates[-1]


def _acic_record(config: dict) -> dict:
    acic = config["acic"]
    folder = DATA_DIR / "acic"
    input_path = folder / "input_2016.RData"
    parameters_path = folder / "parameters_2016.RData"
    description_path = folder / "DESCRIPTION"
    names = deidentified_names()
    if arm_b_is_defined(names):
        raise RuntimeError("ACIC columns are no longer the de-identified x_ names; stop and revise the arm rule")
    truth_path = folder / "generated" / f"parameter{int(acic['parameter'])}_ground_truth.csv"
    subprocess.run(
        [
            str(_rscript()),
            str(ROOT / "scripts" / "acic_ground_truth.R"),
            str(acic["parameter"]),
            str(acic["simulation_start"]),
            str(acic["simulation_end"]),
            str(truth_path),
        ],
        cwd=ROOT,
        check=True,
    )
    truth = pd.read_csv(truth_path)
    return {
        "estimator_run": False,
        "reason": (
            "input_2016 columns are x_1 through x_58. The manual lists Collaborative "
            "Perinatal Project names and does not state that the list is column order. "
            "Arm B was not formed."
        ),
        "package": acic["package"],
        "version": acic["version"],
        "license": acic["license"],
        "r_version_path": str(_rscript()),
        "parameter": int(acic["parameter"]),
        "parameter_reason": acic["parameter_reason"],
        "simulations": f"{acic['simulation_start']}-{acic['simulation_end']}",
        "n_simulations": int(len(truth)),
        "rows_per_simulation": int(truth["n"].iloc[0]),
        "mean_prevalence": float(truth["prevalence"].mean()),
        "mean_true_ate": float(truth["ate"].mean()),
        "sd_true_ate": float(truth["ate"].std(ddof=1)),
        "mean_true_att": float(truth["att"].mean()),
        "sd_true_att": float(truth["att"].std(ddof=1)),
        "sha256_description": _download(acic["description_url"], description_path),
        "sha256_input_2016": _download(acic["input_url"], input_path),
        "sha256_parameters_2016": _download(acic["parameters_url"], parameters_path),
        "sha256_ground_truth": _sha256(truth_path),
        "stored_outside_git": str(folder),
    }


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    results = {
        "config": "configs/milestone1.json",
        "estimator": "cross_fit_aipw",
        "interval": "cross_fit_influence_function",
        "units_trimmed": 0,
        "toy_confounding": _toy_block(config, confounding_clinical, "confounding_clinical"),
        "toy_noise": _toy_block(config, noise_extra, "noise_extra"),
        "ihdp": _ihdp_block(config),
        "acic": _acic_record(config),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({key: results[key] for key in ("toy_confounding", "toy_noise", "ihdp", "acic")}, indent=2))


if __name__ == "__main__":
    main()
