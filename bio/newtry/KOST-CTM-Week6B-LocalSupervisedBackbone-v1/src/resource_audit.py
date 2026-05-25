"""Read-only input audit for Week6B."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import AUX, BIO_ROOT, DATAHUB, ROOT, WEEK2, WEEK3B, WEEK5B, WEEK5B2, WEEK6A, file_record, project_path, write_json


def _path(config: dict[str, Any], key: str, default: Path) -> Path:
    value = config.get("paths", {}).get(key)
    return project_path(value) if value else default


def run(config: dict[str, Any]) -> dict[str, Any]:
    week2 = _path(config, "week2_root", WEEK2)
    week3b = _path(config, "week3b_root", WEEK3B)
    week5b = _path(config, "week5b_root", WEEK5B)
    week5b2 = _path(config, "week5b2_root", WEEK5B2)
    week6a = _path(config, "week6a_root", WEEK6A)
    aux = _path(config, "aux_root", AUX)
    current_manifest = _path(config, "current_train_manifest", DATAHUB / "manifests/splits/fvc2004_current_finetune_train.csv")

    resources = [
        file_record(week6a / "results/week6a_decision.json", "Week6A decision", True),
        file_record(week6a / "reports/week6a_minutiae_local_feasibility_report.md", "Week6A report", True),
        file_record(week6a / "results/week6a_dev_eval_summary.csv", "Week6A local descriptor dev summary", False),
        file_record(week5b2 / "results/week5b2_adapter_effect_decision.json", "Week5B2 adapter effect decision", True),
        file_record(week5b2 / "reports/week5b2_adapter_effect_audit_report.md", "Week5B2 adapter report", True),
        file_record(week5b / "results/data_source_manifest.json", "Week5B data source manifest", False),
        file_record(week3b / "protocol_dev/db1_diagnostic_protocol.json", "DB1 diagnostic protocol", True),
        file_record(week3b / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 guardrail JSON only", True),
        file_record(current_manifest, "current-protocol finetune train manifest", True),
        file_record(week2 / "results/fresh_split_manifest.csv", "DB1 split manifest", True),
        file_record(week2 / "results/fresh_split_manifest.json", "DB1 split metadata", True),
        file_record(week2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs", True),
        file_record(week2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs", True),
        file_record(week2 / "pair_tables/pairs_final_test.csv", "DB1 final diagnostic pairs", True),
        file_record(week2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "DB1 G2 baseline embeddings", True),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv", "KOST-KG calibration baseline scores", True),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv", "KOST-KG validation baseline scores", True),
        file_record(week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv", "KOST-KG final diagnostic baseline scores", True),
        file_record(aux / "checkpoints/A1_global_only_constrained_epoch1.5.pth", "Auxiliary global checkpoint priority 1", True),
        file_record(BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth", "H1/G2-compatible checkpoint priority 2", False),
    ]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    payload = {
        "resources": resources,
        "missing_required": missing_required,
        "blocking_issues": missing_required,
        "read_only": True,
        "DB2_guardrail_read": (week3b / "protocol_confirm_guardrails/db2_confirm_guardrail.json").exists(),
        "DB2_accessed": False,
        "DB2_image_contents_accessed": False,
        "DB2_evaluated": False,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload

