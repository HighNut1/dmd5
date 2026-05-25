"""Resource audit for Week3C. DB2 access is limited to guardrail JSON."""

from __future__ import annotations

from typing import Any

from . import FINAL, KOST_V1, PHASE2B, ROOT, WEEK2, WEEK2F, WEEK3B, file_record, write_json


def run() -> dict[str, Any]:
    resources = []
    required = [
        (WEEK3B / "results/week3b_decision.json", "Week3B decision"),
        (WEEK3B / "protocol_dev/db1_diagnostic_protocol.json", "DB1 diagnostic protocol"),
        (WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 confirm guardrail"),
        (WEEK3B / "protocol_dev/week3c_domain_generalization_dev_protocol.json", "Week3C dev protocol"),
        (WEEK3B / "reports/week3b_baseline_repair_dev_protocol_report.md", "Week3B report"),
        (WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "DB1 G2 embeddings"),
        (WEEK2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs"),
        (WEEK2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs"),
        (WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 final pairs"),
        (WEEK2 / "pair_tables/pairs_final_allpairs.csv", "DB1 final allpairs"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv", "C0 calibration scores"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv", "C0 validation scores"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv", "C0 final scores"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_eval.json", "C0 fresh eval"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_threshold.json", "C0 threshold"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_znorm_manifest.json", "C0 zNorm manifest"),
        (WEEK2F / "results/component_distribution_audit.json", "Week2F component audit"),
        (WEEK2F / "results/threshold_failure_audit.json", "Week2F threshold audit"),
        (WEEK2F / "results/score_distribution_audit.json", "Week2F score audit"),
    ]
    optional = [
        (FINAL / "results/final_candidate_metrics.json", "FinalCandidate metrics"),
        (PHASE2B / "results/security_confirm_summary.json", "Phase2B security summary"),
        (KOST_V1 / "reports/method_spec_kost_kg_h2_znorm_t11.md", "KOST v1/H2 template spec"),
    ]
    for path, role in required:
        resources.append(file_record(path, role, True))
    for path, role in optional:
        resources.append(file_record(path, role, False))
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    db2_guardrail = WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json"
    payload: dict[str, Any] = {
        "resources": resources,
        "required_found": sum(1 for r in resources if r["required"] and r["found"]),
        "required_total": sum(1 for r in resources if r["required"]),
        "summary": {
            "week3b_found": sum(1 for r in resources if r["role"].startswith("Week3B") or r["role"] in {"DB1 diagnostic protocol", "DB2 confirm guardrail", "Week3C dev protocol"}),
            "db1_found": sum(1 for r in resources if r["role"].startswith("DB1") or r["role"].startswith("C0") or r["role"].startswith("Week2F")),
            "db2_accessed": False,
        },
        "missing_required": missing_required,
        "blocking_issue": bool(missing_required),
        "DB2_accessed": False,
        "DB2_guardrail_json_read_only": db2_guardrail.exists(),
        "DB2_images_read": False,
        "DB2_split_built": False,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
