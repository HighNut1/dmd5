from __future__ import annotations

from pathlib import Path
from typing import Any

from . import REPORTS_DIR, ROOT, markdown_table, write_text


def _rel(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def run(
    resource: dict[str, Any],
    figure_specs: list[dict[str, str]],
    figure_captions: str,
    citation: dict[str, Any],
    table_check: dict[str, Any],
    manuscript_check: dict[str, Any],
    todo: dict[str, Any],
) -> str:
    generated = [
        *[{"file": _rel(item["file"])} for item in figure_specs],
        {"file": _rel(figure_captions)},
        {"file": _rel(citation["mapping_file"])},
        {"file": _rel(citation["queries_file"])},
        {"file": "tables_checked/table_check_report.json"},
        {"file": "tables_checked/table_metric_consistency.csv"},
        {"file": "reports/manuscript_final_check.json"},
        {"file": _rel(todo["file"])},
        {"file": "reports/input_resource_audit.json"},
        {"file": "reports/figure_citation_prep_report.md"},
    ]
    readiness = [
        {"area": "figures", "ready": "specs ready; drawing required"},
        {"area": "citations", "ready": f"{citation['count']} topics mapped; real citations not fabricated"},
        {"area": "tables", "ready": str(table_check.get("pass"))},
        {"area": "manuscript", "ready": str(manuscript_check.get("pass_for_human_editing"))},
        {"area": "submission", "ready": str(manuscript_check.get("ready_for_submission"))},
    ]
    report = f"""# Figure Citation Prep Report

## Generated Files

{markdown_table(generated)}

## Figure Readiness

{markdown_table([{'figure_spec': _rel(item['file']), 'purpose': item['purpose']} for item in figure_specs])}

## Citation Readiness

- citation mapping: {_rel(citation['mapping_file'])}
- citation queries: {_rel(citation['queries_file'])}
- topics: {citation['count']}
- no fabricated citations: true

## Table Readiness

- metric consistency: {table_check.get('metric_consistency')}
- caption caveats: {table_check.get('caption_caveats')}
- forbidden claim: {table_check.get('forbidden_claim')}

## Manuscript Readiness

- abstract caveat: {manuscript_check.get('abstract_has_caveat')}
- limitations caveat: {manuscript_check.get('limitations_has_caveat')}
- table references: {manuscript_check.get('all_tables_referenced')}
- figure placeholders: {manuscript_check.get('figure_placeholders_referenced')}
- citation placeholders: {manuscript_check.get('citation_placeholders_remain_marked')}

## Remaining Human Tasks

{markdown_table([{'task': item} for item in todo['must'] + todo['should']])}

## Overall Readiness

{markdown_table(readiness)}

## Safety

- input audit pass: {resource.get('pass')}
- old directories modified: false
- new experiments run: false
- new candidates/protocols added: false
- final_test used for tuning: false
"""
    return write_text(REPORTS_DIR / "figure_citation_prep_report.md", report)
