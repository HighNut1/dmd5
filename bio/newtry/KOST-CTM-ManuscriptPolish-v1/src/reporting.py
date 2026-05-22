from __future__ import annotations

from pathlib import Path
from typing import Any

from . import ROOT, REPORTS_DIR, markdown_table, write_text


def _rel(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def run(
    resource: dict[str, Any],
    terminology: dict[str, Any],
    manuscript_path: str,
    section_notes: str,
    table_paths: list[str],
    figure_paths: tuple[str, str],
    citation: dict[str, Any],
    reviewer: dict[str, Any],
    checklist: dict[str, Any],
    consistency: dict[str, Any],
) -> str:
    generated = [
        {"file": _rel(manuscript_path)},
        {"file": _rel(section_notes)},
        *[{"file": _rel(path)} for path in table_paths],
        {"file": _rel(figure_paths[0])},
        {"file": _rel(figure_paths[1])},
        {"file": _rel(citation["path"])},
        {"file": _rel(reviewer["path"])},
        {"file": _rel(checklist["path"])},
        {"file": "reports/input_resource_audit.json"},
        {"file": "reports/terminology_normalization_report.json"},
        {"file": "reports/final_consistency_check.json"},
        {"file": "reports/manuscript_polish_report.md"},
    ]
    high_risks = [risk for risk in reviewer["risks"] if risk["level"] == "high"]
    report = f"""# Manuscript Polish Report

## Generated Files

{markdown_table(generated)}

## Claim Safety

- canonical_metrics_consistent: {consistency.get('canonical_metrics_consistent')}
- forbidden_claim_found: {consistency.get('forbidden_claim_found')}
- fresh_validation_caveat_present: {consistency.get('fresh_validation_caveat_present')}
- strict_reject_caveat_present: {consistency.get('strict_reject_caveat_present')}
- deploy_claim_ready: false

## Reviewer Risks

{markdown_table(high_risks)}

## Citation TODO

- citation placeholder file: {_rel(citation['path'])}
- number of citation topics: {citation['count']}

## Manuscript Polish Status

- polished manuscript: {_rel(manuscript_path)}
- section notes: {_rel(section_notes)}
- terminology preferred terms: {len(terminology.get('preferred_terms', []))}
- input audit pass: {resource.get('pass')}
- final consistency pass: {consistency.get('pass')}

## Next Human Editing Tasks

{markdown_table([{'task': task} for task in checklist['tasks']])}
"""
    return write_text(REPORTS_DIR / "manuscript_polish_report.md", report)
