from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    CLAIM_REPORTS,
    CLAIM_RESULTS,
    DRAFT_MANUSCRIPT,
    DRAFT_REPORTS,
    DRAFT_TABLES,
    FINAL_PAPER,
    FINAL_REPORTS,
    FINAL_RESULTS,
    REPORTS_DIR,
    file_record,
    write_json,
)


def _records(paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    return {name: file_record(path, required=True) for name, path in paths.items()}


def _glob_records(root: Path, pattern: str) -> dict[str, dict[str, Any]]:
    matches = sorted(root.glob(pattern))
    return {path.name: file_record(path, required=True) for path in matches}


def run(allow_missing_optional: bool = False) -> dict[str, Any]:
    draft_paths = {
        "manuscript": DRAFT_MANUSCRIPT,
        "manuscript_consistency_check": DRAFT_REPORTS / "manuscript_consistency_check.json",
        "manuscript_draft_report": DRAFT_REPORTS / "manuscript_draft_report.md",
    }
    final_paths = {
        "final_candidate_metrics": FINAL_RESULTS / "final_candidate_metrics.json",
        "final_decision": FINAL_RESULTS / "final_decision.json",
        "final_candidate_report": FINAL_REPORTS / "kost_ctm_final_candidate_report.md",
        "method_spec": FINAL_REPORTS / "method_spec_kost_kg_h2_znorm_t11.md",
        "failure_history": FINAL_REPORTS / "failure_history.md",
    }
    claim_paths = {
        "claim_audit_report": CLAIM_REPORTS / "kost_ctm_claim_audit_report.md",
        "final_claim_matrix": CLAIM_RESULTS / "final_claim_matrix.json",
        "claim_language_audit": CLAIM_RESULTS / "claim_language_audit.json",
        "security_claim_audit": CLAIM_RESULTS / "security_claim_audit.json",
        "threshold_claim_audit": CLAIM_RESULTS / "threshold_claim_audit.json",
        "limitations_audit": CLAIM_RESULTS / "limitations_audit.json",
    }

    resources = {
        "manuscript_draft": {
            **_records(draft_paths),
            "tables": {
                "found": bool(list(DRAFT_TABLES.glob("*.md"))),
                "missing": not bool(list(DRAFT_TABLES.glob("*.md"))),
                "path": str(DRAFT_TABLES / "*.md"),
                "read_only": True,
                "files": _glob_records(DRAFT_TABLES, "*.md"),
            },
        },
        "final_candidate": {**_records(final_paths), "paper_assets": _glob_records(FINAL_PAPER, "*.md")},
        "claim_audit": _records(claim_paths),
    }

    missing_required: list[str] = []
    for group_name, group in resources.items():
        for name, record in group.items():
            if isinstance(record, dict) and "files" in record:
                if record.get("missing"):
                    missing_required.append(f"{group_name}.{name}")
                continue
            if isinstance(record, dict) and "found" in record and record.get("missing"):
                missing_required.append(f"{group_name}.{name}")
            if isinstance(record, dict) and "found" not in record:
                for child_name, child in record.items():
                    if child.get("missing"):
                        missing_required.append(f"{group_name}.{name}.{child_name}")

    payload = {
        "resources": resources,
        "missing_required": missing_required,
        "missing_optional": [],
        "allow_missing_optional": allow_missing_optional,
        "read_only": True,
        "pass": not missing_required,
    }
    write_json(REPORTS_DIR / "input_resource_audit.json", payload)
    if missing_required:
        raise FileNotFoundError(f"Missing required polish resources: {missing_required}")
    return payload
