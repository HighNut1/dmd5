from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import RESULTS_DIR, write_json


MICRO_DIR = RESULTS_DIR / "micro_matrix"


MICRO_CANDIDATES: list[dict[str, Any]] = [
    {
        "name": "H1_baseline_no_train",
        "scope": "none",
        "steps": 0,
        "lr": 0.0,
        "hard_k": 0,
        "lambda_reg": 0.0,
        "lambda_boundary": 0.0,
        "lambda_hard": 0.0,
        "lambda_preserve": 0.0,
        "is_baseline": True,
    },
    {
        "name": "H2_head_s2_lr1e7_k128",
        "scope": "head_only",
        "steps": 2,
        "lr": 1e-7,
        "hard_k": 128,
        "lambda_reg": 1.0,
        "lambda_boundary": 0.1,
        "lambda_hard": 0.2,
        "lambda_preserve": 5.0,
        "is_baseline": False,
    },
    {
        "name": "H3_head_s4_lr1e7_k128",
        "scope": "head_only",
        "steps": 4,
        "lr": 1e-7,
        "hard_k": 128,
        "lambda_reg": 1.0,
        "lambda_boundary": 0.1,
        "lambda_hard": 0.2,
        "lambda_preserve": 5.0,
        "is_baseline": False,
    },
    {
        "name": "H4_head_s4_lr5e8_k256",
        "scope": "head_only",
        "steps": 4,
        "lr": 5e-8,
        "hard_k": 256,
        "lambda_reg": 1.0,
        "lambda_boundary": 0.1,
        "lambda_hard": 0.2,
        "lambda_preserve": 5.0,
        "is_baseline": False,
    },
    {
        "name": "L2_l4h_s2_lr5e8_k128",
        "scope": "layer4_head",
        "steps": 2,
        "lr": 5e-8,
        "hard_k": 128,
        "lambda_reg": 1.0,
        "lambda_boundary": 0.05,
        "lambda_hard": 0.1,
        "lambda_preserve": 8.0,
        "is_baseline": False,
    },
    {
        "name": "L3_l4h_s4_lr5e8_k128",
        "scope": "layer4_head",
        "steps": 4,
        "lr": 5e-8,
        "hard_k": 128,
        "lambda_reg": 1.0,
        "lambda_boundary": 0.05,
        "lambda_hard": 0.1,
        "lambda_preserve": 8.0,
        "is_baseline": False,
    },
    {
        "name": "L4_l4h_s4_lr1e8_k256",
        "scope": "layer4_head",
        "steps": 4,
        "lr": 1e-8,
        "hard_k": 256,
        "lambda_reg": 1.0,
        "lambda_boundary": 0.05,
        "lambda_hard": 0.2,
        "lambda_preserve": 8.0,
        "is_baseline": False,
    },
]


def registry_path() -> Path:
    return MICRO_DIR / "pre_registered_candidates.json"


def write_candidate_registry(*, max_candidates: int | None = None, force: bool = True) -> dict[str, Any]:
    MICRO_DIR.mkdir(parents=True, exist_ok=True)
    candidates = list(MICRO_CANDIDATES)
    if max_candidates is not None:
        baseline = [row for row in candidates if row.get("is_baseline")]
        real = [row for row in candidates if not row.get("is_baseline")][: int(max_candidates)]
        candidates = baseline + real
    payload = {
        "registry_version": 1,
        "pre_registered_before_training": True,
        "final_test_feedback_can_change_matrix": False,
        "fusion_weight_search": False,
        "baseline": "H1_baseline_no_train",
        "candidates": candidates,
        "num_train_candidates": int(sum(1 for row in candidates if not row.get("is_baseline"))),
        "final_test_used_for_training": False,
        "final_test_used_for_matrix_selection": False,
    }
    if force or not registry_path().exists():
        write_json(registry_path(), payload)
    return payload


def load_candidate_registry(path: Path | None = None) -> dict[str, Any]:
    path = Path(path or registry_path())
    return json.loads(path.read_text(encoding="utf-8"))

