from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    CLAIM_REPORTS,
    CLAIM_RESULTS,
    FINAL_PAPER,
    FINAL_RESULTS,
    POLISH_CHECKLIST,
    POLISH_CITATIONS,
    POLISH_FIGURE_PLAN,
    POLISH_MANUSCRIPT,
    POLISH_REPORTS,
    POLISH_TABLES,
    REPORTS_DIR,
    TABLE_FILES,
    file_record,
    write_json,
)


def _records(paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    return {name: file_record(path, required=True) for name, path in paths.items()}


def _glob_records(root: Path, pattern: str) -> dict[str, dict[str, Any]]:
    return {path.name: file_record(path, required=True) for path in sorted(root.glob(pattern))}


def run(allow_missing_optional: bool = False) -> dict[str, Any]:
    polish_paths = {
        "manuscript": POLISH_MANUSCRIPT,
        "figure_plan": POLISH_FIGURE_PLAN / "figure_plan.md",
        "figure_captions": POLISH_FIGURE_PLAN / "figure_captions.md",
        "citation_todo": POLISH_CITATIONS / "citation_todo.md",
        "submission_checklist": POLISH_CHECKLIST / "submission_checklist.md",
        "final_consistency_check": POLISH_REPORTS / "final_consistency_check.json",
        "reviewer_risk_audit": POLISH_REPORTS / "reviewer_risk_audit.md",
    }
    final_paths = {"final_candidate_metrics": FINAL_RESULTS / "final_candidate_metrics.json"}
    claim_paths = {
        "final_claim_matrix": CLAIM_RESULTS / "final_claim_matrix.json",
        "claim_audit_report": CLAIM_REPORTS / "kost_ctm_claim_audit_report.md",
    }
    table_records = {name: file_record(POLISH_TABLES / name, required=True) for name in TABLE_FILES}
    resources: dict[str, Any] = {
        "manuscript_polish": {**_records(polish_paths), "tables_with_caption": table_records},
        "final_candidate": {**_records(final_paths), "paper_assets": _glob_records(FINAL_PAPER, "*")},
        "claim_audit": _records(claim_paths),
    }
    missing_required: list[str] = []
    for group_name, group in resources.items():
        for name, record in group.items():
            if isinstance(record, dict) and "found" in record:
                if record.get("missing"):
                    missing_required.append(f"{group_name}.{name}")
            elif isinstance(record, dict):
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
        raise FileNotFoundError(f"Missing required FigureCitationPrep resources: {missing_required}")
    return payload
