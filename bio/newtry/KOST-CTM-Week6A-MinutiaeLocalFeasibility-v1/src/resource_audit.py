"""Read-only input resource audit for Week6A."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    BIO_ROOT,
    DB1_IMAGE_DIR,
    ROOT,
    WEEK2,
    WEEK3B,
    WEEK4A,
    WEEK4B,
    WEEK5A,
    WEEK5B2,
    file_record,
    write_json,
)


def _configured_path(config: dict[str, Any], key: str, default: Path) -> Path:
    value = config.get("paths", {}).get(key)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else BIO_ROOT / path


def run(config: dict[str, Any]) -> dict[str, Any]:
    week2 = _configured_path(config, "week2_root", WEEK2)
    week3b = _configured_path(config, "week3b_root", WEEK3B)
    week4a = _configured_path(config, "week4a_root", WEEK4A)
    week4b = _configured_path(config, "week4b_root", WEEK4B)
    week5a = _configured_path(config, "week5a_root", WEEK5A)
    week5b2 = _configured_path(config, "week5b2_root", WEEK5B2)
    db1_image_dir = _configured_path(config, "db1_image_dir", DB1_IMAGE_DIR)

    resources = [
        file_record(week5b2 / "results/week5b2_adapter_effect_decision.json", "Week5B2 adapter effect decision", True),
        file_record(week5b2 / "reports/week5b2_adapter_effect_audit_report.md", "Week5B2 adapter effect report", True),
        file_record(week5a / "results/architecture_option_ranking.json", "Week5A architecture ranking", True),
        file_record(week5a / "reports/week5a_local_backbone_audit_report.md", "Week5A local backbone audit report", True),
        file_record(week4a / "results/week4a_decision.json", "Week4A decision", True),
        file_record(week4a / "results/week4a_oracle_upper_bound_summary.json", "Week4A upper-bound summary", True),
        file_record(week4b / "results/week4b_feasibility_decision.json", "Week4B feasibility decision", True),
        file_record(week3b / "protocol_dev/db1_diagnostic_protocol.json", "DB1 diagnostic protocol", True),
        file_record(week3b / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 confirm guardrail metadata only", True),
        file_record(week2 / "results/fresh_image_manifest.csv", "DB1 image manifest", False),
        file_record(db1_image_dir, "DB1_A image directory", True),
        file_record(week2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pair table", True),
        file_record(week2 / "pair_tables/pairs_validation.csv", "DB1 validation pair table", True),
        file_record(week2 / "pair_tables/pairs_final_test.csv", "DB1 final diagnostic pair table", True),
        file_record(week2 / "pair_tables/pairs_final_allpairs.csv", "DB1 final allpairs pair table", True),
        file_record(week2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "DB1 G2 embeddings", False),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv", "Week2 KOST-KG calibration scores", True),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv", "Week2 KOST-KG validation scores", True),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv", "Week2 KOST-KG final diagnostic scores", True),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_allpairs.csv", "Week2 KOST-KG final allpairs scores", True),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_eval.json", "Week2 KOST-KG fresh eval", True),
    ]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]

    db2_guardrail = week3b / "protocol_confirm_guardrails/db2_confirm_guardrail.json"
    payload = {
        "resources": resources,
        "missing_required": missing_required,
        "blocking_issues": missing_required,
        "read_only": True,
        "DB2_guardrail_read": db2_guardrail.exists(),
        "DB2_accessed": False,
        "DB2_image_contents_accessed": False,
        "DB2_evaluated": False,
        "notes": [
            "DB2 guardrail JSON is audited as metadata only.",
            "No DB2 image path is opened by this module.",
        ],
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload

