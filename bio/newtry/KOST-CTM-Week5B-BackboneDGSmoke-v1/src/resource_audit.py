"""Read-only resource audit for Week5B."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, WEEK2, WEEK3B, WEEK4A, WEEK4B, WEEK5A, file_record, read_json, write_json


def run(config: dict[str, Any]) -> dict[str, Any]:
    key_paths = [
        (WEEK5A / "results/architecture_option_ranking.json", "Week5A architecture ranking", True),
        (WEEK5A / "plans/week5b_codex_prompt_draft.txt", "Week5A Week5B prompt draft", True),
        (WEEK5A / "reports/week5a_local_backbone_audit_report.md", "Week5A report", True),
        (WEEK4A / "results/week4a_decision.json", "Week4A decision", True),
        (WEEK4B / "results/week4b_feasibility_decision.json", "Week4B decision", True),
        (WEEK3B / "protocol_dev/db1_diagnostic_protocol.json", "DB1 diagnostic protocol", True),
        (WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 confirm guardrail", True),
        (WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "DB1 G2 embeddings", True),
        (WEEK2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs", True),
        (WEEK2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs", True),
        (WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 final pairs", True),
        (WEEK2 / "results/fresh_split_manifest.json", "DB1 split manifest", True),
        (BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1", "Auxiliary branch", False),
        (BIO_ROOT / "RawBinary-Backbone-TailImprove", "RawBinary backbone branch", False),
        (BIO_ROOT / "BQCT-Guided-Margin-Retrain-v3", "BQCT branch", False),
        (BIO_ROOT / "CTM-Net-v1", "CTM-Net branch", False),
    ]
    resources = [file_record(p, role, req) for p, role, req in key_paths]
    current_candidates = []
    for raw in config.get("current_protocol_embedding_candidates", []):
        p = BIO_ROOT / raw
        current_candidates.append(file_record(p, "current-protocol embedding candidate", False))
    resources.extend(current_candidates)
    db2_guard = read_json(WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", {})
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    payload = {
        "resources": resources,
        "missing_required": missing_required,
        "blocking_issues": missing_required,
        "selected_init": "resolved_later",
        "data_sources": {
            "db1_g2_embeddings": config.get("db1_g2_embeddings"),
            "current_protocol_embedding_candidates_found": sum(1 for r in current_candidates if r["found"]),
        },
        "KOST_resources": {
            "selected_dims_rule": config.get("selected_dims_rule"),
            "H2_KG_wrapper": "unchanged; applied as diagnostic KOST-compatible adapter after export",
            "zNorm_T11": "diagnostic threshold fit from DB1 calibration+validation only",
        },
        "DB2_accessed": False,
        "DB2_images_read": False,
        "DB2_evaluated": False,
        "DB2_guardrail": {
            "path": db2_guard.get("path"),
            "do_not_evaluate_now": db2_guard.get("do_not_evaluate_now"),
            "no_development_access": db2_guard.get("no_development_access"),
        },
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
