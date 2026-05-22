from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import RESULTS_DIR, write_json


PHASE1A_DIR = RESULTS_DIR / "phase1a"


def _candidate(
    name: str,
    *,
    steps: int,
    lr: float,
    hard_k: int,
    lambda_hard: float,
    lambda_preserve: float,
    seed: int = 20260521,
) -> dict[str, Any]:
    return {
        "name": name,
        "scope": "layer4_head",
        "steps": int(steps),
        "lr": float(lr),
        "hard_k": int(hard_k),
        "lambda_reg": 1.0,
        "lambda_boundary": 0.05,
        "lambda_hard": float(lambda_hard),
        "lambda_preserve": float(lambda_preserve),
        "seed": int(seed),
        "is_baseline": False,
    }


PHASE1A_CANDIDATES: list[dict[str, Any]] = [
    {"name": "B0_H1_baseline_no_train", "scope": "none", "steps": 0, "lr": 0.0, "hard_k": 0, "lambda_reg": 0.0, "lambda_boundary": 0.0, "lambda_hard": 0.0, "lambda_preserve": 0.0, "seed": 20260521, "is_baseline": True},
    _candidate("A1_l4h_s4_lr5e8_k128_h01_p8", steps=4, lr=5e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0),
    _candidate("A2_l4h_s6_lr5e8_k128_h01_p8", steps=6, lr=5e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0),
    _candidate("A3_l4h_s8_lr5e8_k128_h01_p8", steps=8, lr=5e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0),
    _candidate("B1_l4h_s4_lr2e8_k128_h01_p8", steps=4, lr=2e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0),
    _candidate("B2_l4h_s6_lr2e8_k128_h01_p8", steps=6, lr=2e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0),
    _candidate("B3_l4h_s8_lr2e8_k128_h01_p10", steps=8, lr=2e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=10.0),
    _candidate("C1_l4h_s4_lr1e8_k256_h02_p8", steps=4, lr=1e-8, hard_k=256, lambda_hard=0.2, lambda_preserve=8.0),
    _candidate("C2_l4h_s6_lr1e8_k256_h02_p8", steps=6, lr=1e-8, hard_k=256, lambda_hard=0.2, lambda_preserve=8.0),
    _candidate("C3_l4h_s8_lr1e8_k256_h02_p10", steps=8, lr=1e-8, hard_k=256, lambda_hard=0.2, lambda_preserve=10.0),
    _candidate("D1_l4h_s6_lr2e8_k256_h02_p8", steps=6, lr=2e-8, hard_k=256, lambda_hard=0.2, lambda_preserve=8.0),
    _candidate("D2_l4h_s8_lr2e8_k256_h02_p10", steps=8, lr=2e-8, hard_k=256, lambda_hard=0.2, lambda_preserve=10.0),
    _candidate("R1_l4h_s4_lr5e8_k128_h01_p8_seed22", steps=4, lr=5e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0, seed=20260522),
]


def registry_path() -> Path:
    return PHASE1A_DIR / "pre_registered_phase1a_candidates.json"


def write_phase1a_registry(*, max_candidates: int | None = None, force: bool = True) -> dict[str, Any]:
    PHASE1A_DIR.mkdir(parents=True, exist_ok=True)
    candidates = list(PHASE1A_CANDIDATES)
    if max_candidates is not None:
        baseline = [row for row in candidates if row.get("is_baseline")]
        real = [row for row in candidates if not row.get("is_baseline")][: int(max_candidates)]
        candidates = baseline + real
    payload = {
        "registry_version": 1,
        "created_unix_time": float(time.time()),
        "pre_registered_before_training": True,
        "phase1a_is_exploratory_diagnostic": True,
        "scope_constraint": "layer4_head_only",
        "start_checkpoint": "H1_datahub_score_soft_step6",
        "final_test_feedback_can_change_matrix": False,
        "final_test_used_for_training": False,
        "final_test_used_for_matrix_selection": False,
        "candidate_count_including_baseline": int(len(candidates)),
        "train_candidate_count": int(sum(1 for row in candidates if not row.get("is_baseline"))),
        "candidates": candidates,
    }
    if force or not registry_path().exists():
        write_json(registry_path(), payload)
    return payload


def load_phase1a_registry(path: Path | None = None) -> dict[str, Any]:
    path = Path(path or registry_path())
    return json.loads(path.read_text(encoding="utf-8"))

