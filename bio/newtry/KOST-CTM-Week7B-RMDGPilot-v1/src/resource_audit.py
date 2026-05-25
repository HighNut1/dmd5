"""Read-only resource and manifest audit for Week7B."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from . import ROOT, WEEK2, WEEK3B, WEEK6A, WEEK7A, file_record, project_path, read_csv_dicts, read_json, write_json


def _current_count(path: Path) -> int:
    count = 0
    for row in read_csv_dicts(path):
        img = Path(row.get("standard_image_path") or row.get("original_image_path", ""))
        if img.exists():
            count += 1
    return count


def _copy_data_manifest() -> dict[str, Any]:
    src = WEEK7A / "results/week7a_data_manifest.json"
    data = copy.deepcopy(read_json(src))
    data["source_manifest"] = str(src.relative_to(WEEK7A.parent.parent)) if src.exists() else str(src)
    data["week7b_reused_week7a_inner_split"] = True
    data["DB1_final_excluded_from_training"] = True
    data["DB2_excluded"] = True
    data["DB2_accessed"] = False
    write_json(ROOT / "results/week7b_data_manifest.json", data)
    return data


def run(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    current_manifest = project_path(config["paths"]["current_train_manifest"])
    true_dims = project_path(config["paths"]["true_selected_dims"])
    anchor_scores = WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv"
    resources = [
        file_record(WEEK7A / "results/week7a_decision.json", "Week7A decision", True),
        file_record(WEEK7A / "results/week7a_dev_eval_summary.csv", "Week7A dev eval", True),
        file_record(WEEK7A / "results/week7a_db1_diagnostic_eval_summary.csv", "Week7A DB1 diagnostic eval", True),
        file_record(WEEK7A / "results/week7a_security_smoke_summary.csv", "Week7A security smoke", True),
        file_record(WEEK7A / "checkpoints/G1_rmdg_base/last.pth", "Week7A G1 checkpoint", True),
        file_record(WEEK7A / "reports/week7a_rmdg_upstream_report.md", "Week7A report", True),
        file_record(WEEK7A / "results/week7a_data_manifest.json", "Week7A data manifest / inner split", True),
        file_record(current_manifest, "current raw image manifest", True),
        file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv", "historical anchor calibration scores", False),
        file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv", "historical anchor validation scores", False),
        file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv", "historical anchor DB1 final scores", False),
        file_record(WEEK6A / "results/week6a_dev_eval_summary.csv", "Week6A global_KOST dev anchor summary", False),
        file_record(WEEK6A / "results/week6a_db1_diagnostic_eval_summary.csv", "Week6A global_KOST DB1 diagnostic summary", False),
        file_record(true_dims, "true selected dims", True),
        file_record(project_path(config["paths"]["aux_multiview"]), "repo multiview patch generator", False),
        file_record(WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 guardrail JSON only", True),
    ]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    current_count = _current_count(current_manifest)
    blocking = list(missing_required)
    if current_count == 0:
        blocking.append("current raw images unavailable")
    data_manifest = _copy_data_manifest()
    anchor_found = anchor_scores.exists() or (WEEK6A / "results/week6a_dev_eval_summary.csv").exists()
    payload = {
        "resources": resources,
        "week7a_g1_checkpoint": str((WEEK7A / "checkpoints/G1_rmdg_base/last.pth").relative_to(WEEK7A.parent.parent)),
        "historical_absolute_anchor_found": anchor_found,
        "historical_anchor_priority": "Week6A global_KOST summary + Week2 KOST_KG_H2_zNorm_T11_final score files",
        "current_raw_images_available": current_count > 0,
        "current_raw_images_count": current_count,
        "db1_inner_splits_reused_from_week7a": True,
        "db1_inner_train_count": data_manifest.get("db1_inner_train_count", 0),
        "db1_inner_val_count": data_manifest.get("db1_inner_val_count", 0),
        "true_selected_dims": config["paths"]["true_selected_dims"],
        "missing_required": missing_required,
        "blocking_issues": blocking,
        "blocking_issue": bool(blocking),
        "read_only": True,
        "DB2_accessed": False,
        "DB2_image_contents_accessed": False,
        "DB2_evaluated": False,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload, data_manifest
