from __future__ import annotations

from typing import Any

from . import CLAIM_REPORTS, CLAIM_RESULTS, FINAL_PAPER, FINAL_REPORTS, FINAL_RESULTS, REPORTS_DIR, file_record, write_json


def run(allow_missing_optional: bool = False) -> dict[str, Any]:
    final_paths = {
        "final_report": FINAL_REPORTS / "kost_ctm_final_candidate_report.md",
        "method_spec": FINAL_REPORTS / "method_spec_kost_kg_h2_znorm_t11.md",
        "failure_history": FINAL_REPORTS / "failure_history.md",
        "method_equations": FINAL_PAPER / "method_equations.md",
        "table_ablation": FINAL_PAPER / "table_ablation_methods.md",
        "table_security": FINAL_PAPER / "table_security.md",
        "table_threshold": FINAL_PAPER / "table_threshold.md",
        "table_failure_history": FINAL_PAPER / "table_failure_history.md",
        "abstract": FINAL_PAPER / "abstract_draft.md",
        "contributions": FINAL_PAPER / "contribution_bullets.md",
        "limitations": FINAL_PAPER / "limitations.md",
        "metrics": FINAL_RESULTS / "final_candidate_metrics.json",
        "decision": FINAL_RESULTS / "final_decision.json",
    }
    claim_paths = {
        "claim_report": CLAIM_REPORTS / "kost_ctm_claim_audit_report.md",
        "claim_matrix": CLAIM_RESULTS / "final_claim_matrix.json",
        "metric_consistency": CLAIM_RESULTS / "metric_consistency_audit.json",
        "security_claim": CLAIM_RESULTS / "security_claim_audit.json",
        "threshold_claim": CLAIM_RESULTS / "threshold_claim_audit.json",
        "limitations_audit": CLAIM_RESULTS / "limitations_audit.json",
    }
    resources = {
        "final_candidate": {name: file_record(path, True) for name, path in final_paths.items()},
        "claim_audit": {name: file_record(path, True) for name, path in claim_paths.items()},
    }
    missing = []
    for group, records in resources.items():
        for name, rec in records.items():
            if rec["critical"] and not rec["found"]:
                missing.append(f"{group}.{name}")
    payload = {
        "resources": resources,
        "missing_required": missing,
        "missing_optional": [],
        "allow_missing_optional": allow_missing_optional,
        "read_only": True,
        "pass": not missing,
    }
    write_json(REPORTS_DIR / "input_resource_audit.json", payload)
    if missing:
        raise FileNotFoundError(f"Missing required manuscript resources: {missing}")
    return payload
