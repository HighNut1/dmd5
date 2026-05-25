"""Week5A top-level resource audit."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, WEEK3C, WEEK4A, WEEK4B, file_record, write_json


def run() -> dict[str, Any]:
    key_paths = [
        (WEEK4B / "results/week4b_feasibility_decision.json", "Week4B decision", True),
        (WEEK4B / "reports/week4b_local_region_feasibility_report.md", "Week4B report", True),
        (WEEK4B / "results/model_featuremap_audit.json", "Week4B model featuremap audit", True),
        (WEEK4B / "results/security_implication_audit.json", "Week4B security implication audit", True),
        (WEEK4A / "results/week4a_decision.json", "Week4A decision", True),
        (WEEK4A / "reports/week4a_upstream_rescue_audit_report.md", "Week4A report", True),
        (WEEK3C / "results/week3c_decision.json", "Week3C decision", True),
        (BIO_ROOT / "RAB-CTM/results/rab_decision_report.json", "RAB decision", False),
        (BIO_ROOT / "RAB-CTM/results/rab_all_summary.csv", "RAB all summary", False),
        (BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1/results/local_aux_diagnostic.csv", "Aux local diagnostics", False),
        (BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion/v1/results/patch_generation_audit.json", "Multiview patch audit", False),
        (BIO_ROOT / "RawBinary-Backbone-TailImprove", "RawBinary backbone branch", False),
    ]
    resources = [file_record(p, role, req) for p, role, req in key_paths]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    payload: dict[str, Any] = {
        "resources": resources,
        "missing_required": missing_required,
        "blocking_issue": bool(missing_required),
        "DB2_accessed": False,
        "DB2_images_read": False,
        "DB2_evaluated": False,
        "read_only": True,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
