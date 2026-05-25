"""Resource audit for Week4A. DB2 is not accessed."""

from __future__ import annotations

from typing import Any

from . import FINAL, FINAL_D4, KOST_V1, ROOT, WEEK2, WEEK2F, WEEK3B, WEEK3C, file_record, write_json


def run() -> dict[str, Any]:
    required = [
        (WEEK3C / "results/week3c_decision.json", "Week3C decision"),
        (WEEK3C / "results/week3c_dev_eval_summary.csv", "Week3C dev eval"),
        (WEEK3C / "results/week3c_db1_diagnostic_eval_summary.csv", "Week3C DB1 diagnostic eval"),
        (WEEK3C / "results/db1_pair_features_calibration.csv", "Week3C DB1 calibration features"),
        (WEEK3C / "results/db1_pair_features_validation.csv", "Week3C DB1 validation features"),
        (WEEK3C / "results/db1_pair_features_final_diagnostic.csv", "Week3C DB1 final diagnostic features"),
        (WEEK3C / "reports/week3c_domain_robust_dev_report.md", "Week3C report"),
        (WEEK3B / "protocol_dev/db1_diagnostic_protocol.json", "DB1 diagnostic protocol"),
        (WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 guardrail JSON only"),
        (WEEK3B / "protocol_dev/week3c_domain_generalization_dev_protocol.json", "Week3C dev protocol"),
        (WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "DB1 G2 embeddings"),
        (WEEK2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs"),
        (WEEK2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs"),
        (WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 final pairs"),
        (WEEK2 / "pair_tables/pairs_final_allpairs.csv", "DB1 final allpairs"),
    ]
    optional = [
        (FINAL_D4 / "final_d4_manifest.json", "Final-D4 selected dims manifest"),
        (FINAL_D4 / "frozen_d4_summary_for_paper.json", "Final-D4 paper summary"),
        (FINAL / "results/final_candidate_metrics.json", "FinalCandidate metrics"),
        (KOST_V1 / "results/final_candidate_metrics.json", "KOST-v1 metrics"),
        (WEEK2F / "results/component_distribution_audit.json", "Week2F component audit"),
    ]
    resources = [file_record(p, role, True) for p, role in required] + [file_record(p, role, False) for p, role in optional]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    payload: dict[str, Any] = {
        "resources": resources,
        "required_found": sum(1 for r in resources if r["required"] and r["found"]),
        "required_total": sum(1 for r in resources if r["required"]),
        "missing_required": missing_required,
        "blocking_issue": bool(missing_required),
        "DB2_accessed": False,
        "DB2_images_read": False,
        "DB2_evaluated": False,
        "read_only": True,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
