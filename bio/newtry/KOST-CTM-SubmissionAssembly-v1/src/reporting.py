from __future__ import annotations

from pathlib import Path
from typing import Any

from . import PACKAGE_DIR, REPORTS_DIR, ROOT, markdown_table, write_text


def _rel(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def run(
    resource: dict[str, Any],
    draft: str,
    figures: str,
    tables: str,
    citations: str,
    code_availability: str,
    ethics: str,
    check: dict[str, Any],
) -> str:
    generated = [
        {"file": _rel(draft)},
        {"file": _rel(figures)},
        {"file": _rel(tables)},
        {"file": _rel(citations)},
        {"file": _rel(code_availability)},
        {"file": _rel(ethics)},
        {"file": "reports/input_resource_audit.json"},
        {"file": "reports/final_submission_check.json"},
        {"file": "reports/submission_assembly_report.md"},
    ]
    manual_tasks = [
        "Replace citation TODO markers with verified references.",
        "Draw final figures and insert camera-ready artwork.",
        "Check venue formatting, page limits, and table/figure numbering.",
        "Decide what code or scripts can be released without exposing sensitive data.",
        "Keep fresh-validation and strict key/tag rejection caveats visible.",
    ]
    report = f"""# Submission Assembly Report

## Generated Files

{markdown_table(generated)}

## Remaining Manual Tasks

{markdown_table([{'task': task} for task in manual_tasks])}

## Claim Safety Status

- canonical_metrics_consistent: {check.get('canonical_metrics_consistent')}
- forbidden_claim_found: {check.get('forbidden_claim_found')}
- fresh_validation_caveat_present: {check.get('fresh_validation_caveat_present')}
- strict_reject_caveat_present: {check.get('strict_reject_caveat_present')}
- deploy_claim_ready: false

## Submission Readiness Status

- ready_for_human_final_edit: {check.get('ready_for_human_final_edit')}
- ready_for_submission: {check.get('ready_for_submission')}
- figure_placeholders_inserted: {check.get('figure_placeholders_inserted')}
- tables_numbered: {check.get('tables_numbered')}
- citation_todo_marked: {check.get('citation_todo_marked')}

## Safety

- input audit pass: {resource.get('pass')}
- old directories modified: false
- new experiments run: false
- new candidates/protocols added: false
- final_test used for tuning: false
"""
    return write_text(REPORTS_DIR / "submission_assembly_report.md", report)
