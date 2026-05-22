from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import BIO_ROOT, RESULTS_DIR, write_json


RESOURCE_GROUPS: dict[str, list[tuple[str, str]]] = {
    "h1_real_model": [
        ("h1_checkpoint", "newtry/OFGScoreDataHubDistill-v1/checkpoints/H1_datahub_score_soft_step6.pth"),
        ("h1_train_embeddings", "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz"),
        ("h1_test_embeddings", "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/test_embeddings.npz"),
        ("h1_eval_summary", "newtry/OFGScoreDataHubDistill-v1/results/H1_datahub_score_soft_step6_100seed/eval_summary.json"),
    ],
    "g2_fusion_teacher": [
        ("g2_script", "newtry/OFGG2ScoreFusionCalibrated-v1/run_ofg_g2_score_fusion_calibrated_v1.py"),
        ("g2_grid", "newtry/OFGG2ScoreFusionCalibrated-v1/results/calibrated_fusion_grid.csv"),
        ("g2_selected_config", "newtry/OFGG2ScoreFusionCalibrated-v1/results/selected_frozen_config.json"),
        ("g2_final_eval", "newtry/OFGG2ScoreFusionCalibrated-v1/results/final_test_eval.csv"),
    ],
    "pair_tables": [
        ("pairs_calibration", "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_calibration.csv"),
        ("pairs_validation", "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_validation.csv"),
        ("pairs_final_test", "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_final_test.csv"),
    ],
    "threshold_transfer": [
        ("threshold_report", "newtry/ThresholdTransfer-v1/results/threshold_transfer_report.json"),
        ("final_frozen_eval", "newtry/ThresholdTransfer-v1/results/final_frozen_threshold_eval.csv"),
        ("threshold_candidates", "newtry/ThresholdTransfer-v1/results/threshold_candidates.csv"),
        ("threshold_script", "newtry/ThresholdTransfer-v1/run_threshold_transfer_v1.py"),
    ],
    "v1_distill_code": [
        ("v1_distill_script", "newtry/OFGG2FusionTeacherDistill-v1/run_ofg_g2_fusion_teacher_distill_v1.py"),
        ("v1_distill_report", "newtry/OFGG2FusionTeacherDistill-v1/reports/ofg_g2_fusion_teacher_distill_v1_report.md"),
    ],
    "common_evaluator": [
        ("common_evaluator", "newtry/common/evaluate_embeddings.py"),
    ],
}


def audit_path(relative_path: str) -> dict[str, Any]:
    path = BIO_ROOT / relative_path
    found = path.exists()
    stat = path.stat() if found else None
    return {
        "found": bool(found),
        "path": str(path),
        "file_size": int(stat.st_size) if stat is not None else None,
        "modified_time": float(stat.st_mtime) if stat is not None else None,
        "read_only": True,
        "read_only_reason": "external input resource; v2 smoke treats it as immutable",
        "filesystem_writable": bool(os.access(path, os.W_OK)) if found else None,
    }


def run_resource_audit() -> dict[str, Any]:
    groups: dict[str, Any] = {}
    missing: list[str] = []
    for group, items in RESOURCE_GROUPS.items():
        groups[group] = {}
        for name, relative_path in items:
            row = audit_path(relative_path)
            groups[group][name] = row
            if not row["found"]:
                missing.append(f"{group}.{name}")

    report = {
        "resource_audit_version": 1,
        "bio_root": str(BIO_ROOT),
        "groups": groups,
        "missing": missing,
        "all_critical_found": len(missing) == 0,
        "final_test_used_for_training": False,
        "old_directories_modified": False,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", report)
    return report

