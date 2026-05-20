from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .load_pair_scores import load_pair_scores
from .reporting import BASELINE_EER, PREVIOUS_V05_CV_MEAN, PREVIOUS_V05_TEST_EER, RAB_ROOT, ROOT, V05_ROOT, read_json, write_json


V05_REQUIRED = [
    "pair_level_scores.csv",
    "pair_level_score_audit.json",
    "split_protocol_audit.json",
    "pair_split_assignments.csv",
    "calibration_search_grid.csv",
    "validation_selection.csv",
    "test_frozen_config_eval.csv",
    "best_calibrated_fusion_config.json",
    "fa_fr_error_movement.csv",
    "security_eval_report.json",
    "rab_v0_5_decision_report.json",
]

RAB_REQUIRED = [
    "rab_v0_block_eer.csv",
    "rab_v0_error_complementarity.csv",
    "rab_v0_global_plus_region_probe.csv",
]


def sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def item(path: Path) -> dict[str, Any]:
    return {"path": str(path), "found": path.exists(), "sha256": sha256(path) if path.is_file() else None}


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    v05_results = V05_ROOT / "results"
    rab_results = RAB_ROOT / "results"
    found: list[str] = []
    missing: list[str] = []
    for name in V05_REQUIRED:
        path = v05_results / name
        (found if path.exists() else missing).append(str(path))
    for name in RAB_REQUIRED:
        path = rab_results / name
        (found if path.exists() else missing).append(str(path))
    pair_path = v05_results / "pair_level_scores.csv"
    rows = load_pair_scores(pair_path) if pair_path.exists() else []
    num_genuine = sum(1 for row in rows if int(row["is_genuine"]) == 1)
    num_impostor = sum(1 for row in rows if int(row["is_genuine"]) == 0)
    prev_decision = read_json(v05_results / "rab_v0_5_decision_report.json", default={}) or {}
    sec = read_json(v05_results / "security_eval_report.json", default={}) or {}
    best_region = prev_decision.get("best_config", {}).get("selected_regions", [7])
    audit = {
        "found_files": found,
        "missing_files": missing,
        "pair_level_scores_found": pair_path.exists(),
        "num_pairs": len(rows),
        "num_genuine": num_genuine,
        "num_impostor": num_impostor,
        "num_blocks": 16,
        "baseline_eer": BASELINE_EER,
        "previous_v0_5_test_eer": prev_decision.get("best_calibrated_test_eer", PREVIOUS_V05_TEST_EER),
        "previous_v0_5_cv_mean": prev_decision.get("best_cv_mean_eer", PREVIOUS_V05_CV_MEAN),
        "previous_best_region": best_region,
        "previous_security_eval_available": bool(sec.get("security_eval_available", False)),
        "evaluation_valid": pair_path.exists() and len(rows) == 6300 and num_genuine == 210 and num_impostor == 6090 and not missing,
        "resources": {
            "v0_5_results": item(v05_results),
            "rab_ctm_results": item(rab_results),
            "pair_level_scores": item(pair_path),
        },
        "config_path": config.get("config_path"),
        "write_root": str(ROOT),
    }
    write_json(ROOT / "results" / "input_resource_audit.json", audit)
    return audit

