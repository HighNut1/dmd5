"""Resource audit for Week8A synthetic augmentation feasibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import ROOT, WEEK2, WEEK7B, file_record, project_path, read_csv_dicts, read_json, write_json


def _image_count_from_manifest(path: Path) -> int:
    count = 0
    for row in read_csv_dicts(path):
        image_path = Path(row.get("standard_image_path") or row.get("original_image_path") or row.get("path") or "")
        if image_path.exists():
            count += 1
    return count


def _db1_counts() -> dict[str, int]:
    rows = read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv")
    out = {"calibration": 0, "validation": 0, "final": 0}
    for row in rows:
        split = row.get("split", "")
        if split in out:
            out[split] += 1
    return out


def run(config: dict[str, Any]) -> dict[str, Any]:
    current_manifest = project_path(config["paths"]["current_train_manifest"])
    week7b_decision = WEEK7B / "results/week7b_decision.json"
    week7b_selection = WEEK7B / "results/week7b_candidate_selection.json"
    anchor_report = WEEK7B / "results/absolute_anchor_replay_report.json"
    resources = [
        file_record(week7b_decision, "Week7B decision", True),
        file_record(week7b_selection, "Week7B candidate selection", True),
        file_record(WEEK7B / "reports/week7b_rmdg_pilot_report.md", "Week7B report", True),
        file_record(WEEK7B / "checkpoints/P0_week7a_g1_replay/best.pth", "Week7B P0 replay checkpoint", True),
        file_record(anchor_report, "Week7B absolute anchor replay report", False),
        file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv", "P1 calibration score source", False),
        file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv", "P1 validation score source", False),
        file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv", "P1 final diagnostic score source", False),
        file_record(WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "historical DB1 G2 embedding export", False),
        file_record(current_manifest, "current raw image manifest", True),
        file_record(WEEK2 / "results/fresh_split_manifest.csv", "DB1 split manifest", True),
        file_record(project_path(config["paths"]["true_selected_dims"]), "true selected dims source", True),
    ]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    current_count = _image_count_from_manifest(current_manifest)
    db1 = _db1_counts()
    blocking = list(missing_required)
    if current_count == 0:
        blocking.append("current raw image manifest has no readable images")
    payload = {
        "resources": resources,
        "week7b_decision": read_json(week7b_decision),
        "week7b_candidate_selection": read_json(week7b_selection),
        "legacy_anchor_sources": [r for r in resources if "P1" in r["role"] or "historical" in r["role"]],
        "current_raw_images_available": current_count > 0,
        "current_raw_images": current_count,
        "db1_dev_images": db1.get("calibration", 0) + db1.get("validation", 0),
        "db1_final_metadata_count": db1.get("final", 0),
        "db1_final_excluded": True,
        "DB2_accessed": False,
        "DB2_image_contents_accessed": False,
        "DB2_evaluated": False,
        "missing_required": missing_required,
        "blocking_issue": bool(blocking),
        "blocking_issues": blocking,
        "read_only": True,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
