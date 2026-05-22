from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import BIO_ROOT, RESULTS_DIR, write_json


CONFIRM_DIR = RESULTS_DIR / "phase1a_confirm_a1"
REGISTRY_PATH = CONFIRM_DIR / "frozen_confirm_registry.json"
BASE_CANDIDATE = "A1_l4h_s4_lr5e8_k128_h01_p8"
CONFIRM_NOTE = (
    "Phase1A-Confirm-A1 is a frozen single-config confirmatory diagnostic after Phase1A exploratory "
    "final-reference results. Because final reference results have already been observed, any formal deploy "
    "claim still requires a later frozen single-candidate confirmatory protocol or fresh held-out protocol."
)


def frozen_config() -> dict[str, Any]:
    return {
        "base_candidate": BASE_CANDIDATE,
        "init_checkpoint": str(BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/checkpoints/H1_datahub_score_soft_step6.pth"),
        "scope": "layer4_head",
        "steps": 4,
        "lr": 5e-8,
        "hard_k": 128,
        "lambda_reg": 1.0,
        "lambda_boundary": 0.05,
        "lambda_hard": 0.1,
        "lambda_preserve": 8.0,
        "seed_primary": 20260521,
        "teacher": "fixed 0.05*g2_soft_b10_sel + 0.95*g2_ternary_t02_sel",
        "final_test_used_for_training": False,
    }


def repeat_candidates(repeat_seeds: list[int] | None = None) -> list[dict[str, Any]]:
    seeds = [20260521, 20260522, 20260523] if repeat_seeds is None else [int(seed) for seed in repeat_seeds]
    config = frozen_config()
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        rows.append(
            {
                "name": f"A1_confirm_seed{seed}",
                "base_candidate": config["base_candidate"],
                "scope": config["scope"],
                "steps": config["steps"],
                "lr": config["lr"],
                "hard_k": config["hard_k"],
                "lambda_reg": config["lambda_reg"],
                "lambda_boundary": config["lambda_boundary"],
                "lambda_hard": config["lambda_hard"],
                "lambda_preserve": config["lambda_preserve"],
                "seed": int(seed),
                "is_baseline": False,
                "frozen_config_repeat_only": True,
            }
        )
    return rows


def write_frozen_confirm_registry(*, repeat_seeds: list[int] | None = None) -> dict[str, Any]:
    CONFIRM_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = float(time.time())
    payload = {
        "registry_version": 1,
        "registry_timestamp": timestamp,
        "registry_unix_time": timestamp,
        "training_start_timestamp": None,
        "registry_written_before_training": None,
        "no_training_time_candidates_added": True,
        "confirmatory_note": CONFIRM_NOTE,
        "A1_confirm_config": frozen_config(),
        "repeat_seeds": [int(row["seed"]) for row in repeat_candidates(repeat_seeds)],
        "repeat_candidates": repeat_candidates(repeat_seeds),
        "candidate_count": int(len(repeat_candidates(repeat_seeds))),
        "no_new_hyperparameter_search": True,
        "final_test_used_for_training": False,
        "final_test_used_for_config_selection": False,
    }
    write_json(REGISTRY_PATH, payload)
    return payload


def stamp_training_start(registry: dict[str, Any]) -> dict[str, Any]:
    training_start = float(time.time())
    out = dict(registry)
    out["training_start_timestamp"] = training_start
    out["registry_written_before_training"] = bool(float(out["registry_timestamp"]) <= training_start)
    out["no_training_time_candidates_added"] = True
    write_json(REGISTRY_PATH, out)
    return out


def load_frozen_confirm_registry(path: Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or REGISTRY_PATH).read_text(encoding="utf-8"))
