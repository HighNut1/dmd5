"""Read-only resource audit for Week7A."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import AUX, BIO_ROOT, ROOT, WEEK2, WEEK3B, WEEK5A, WEEK5B2, WEEK6A, WEEK6B, file_record, project_path, read_csv_dicts, write_json


def _p(config: dict[str, Any], key: str, default: Path) -> Path:
    value = config.get("paths", {}).get(key)
    return project_path(value) if value else default


def _current_manifest_ok(path: Path) -> tuple[bool, int]:
    rows = read_csv_dicts(path)
    count = 0
    for row in rows:
        img = Path(row.get("standard_image_path") or row.get("original_image_path", ""))
        if img.exists():
            count += 1
    return count > 0, count


def run(config: dict[str, Any]) -> dict[str, Any]:
    current_manifest = _p(config, "current_train_manifest", BIO_ROOT / "DataHub/v1/manifests/splits/fvc2004_current_finetune_train.csv")
    current_ok, current_count = _current_manifest_ok(current_manifest)
    aux = _p(config, "aux_root", AUX)
    resources = [
        file_record(WEEK5A / "results/architecture_option_ranking.json", "Week5A architecture decision/ranking", False),
        file_record(WEEK5B2 / "results/week5b2_adapter_effect_decision.json", "Week5B2 decision", False),
        file_record(WEEK6A / "results/week6a_decision.json", "Week6A decision", False),
        file_record(WEEK6B / "results/week6b_decision.json", "Week6B decision", False),
        file_record(current_manifest, "current-protocol raw/standard image manifest", True),
        file_record(WEEK2 / "results/fresh_split_manifest.csv", "DB1 split manifest", True),
        file_record(WEEK2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs", True),
        file_record(WEEK2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs", True),
        file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 final diagnostic pairs", True),
        file_record(WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 guardrail JSON only", True),
        file_record(aux / "checkpoints/A2_local_guided_global_epoch1.5.pth", "local auxiliary checkpoint priority", False),
        file_record(aux / "checkpoints/A1_global_only_constrained_epoch1.5.pth", "global auxiliary checkpoint fallback", True),
        file_record(aux / "multiview_patch_generator_aux.py", "repo multiview patch generator resource", False),
        file_record(project_path(config["paths"]["true_selected_dims"]), "true selected dims source", False),
        file_record(project_path(config["paths"]["h2_meta"]), "KOST H2 meta", False),
        file_record(project_path(config["paths"]["kg_meta"]), "KOST KG meta", False),
        file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_threshold.json", "KOST zNorm/T11 threshold reference", False),
    ]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    blocking = list(missing_required)
    if not current_ok:
        blocking.append("current raw/standard images unavailable")
    payload = {
        "resources": resources,
        "current_raw_images_available": current_ok,
        "current_raw_images_count": current_count,
        "missing_required": missing_required,
        "blocking_issues": blocking,
        "blocking_issue": bool(blocking),
        "stop_before_training": bool(blocking),
        "read_only": True,
        "DB2_accessed": False,
        "DB2_image_contents_accessed": False,
        "DB2_evaluated": False,
        "selected_dims_source": config["paths"]["true_selected_dims"],
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload

