from __future__ import annotations

from typing import Any

from . import MANUSCRIPT_DIR, REPORTS_DIR, TABLES_DIR, markdown_table, write_text


def write_manuscript(sections: list[str]) -> str:
    text = "\n\n".join(section.strip() for section in sections if section.strip()) + "\n"
    path = MANUSCRIPT_DIR / "kost_ctm_manuscript_draft.md"
    write_text(path, text)
    return str(path)


def write_report(resource: dict[str, Any], consistency: dict[str, Any], table_paths: dict[str, str], sections: list[str]) -> dict[str, Any]:
    table_rows = [{"table": name, "path": path} for name, path in table_paths.items()]
    missing_sources = resource.get("missing_required", [])
    generated = [
        {"file": "manuscript/kost_ctm_manuscript_draft.md"},
        *[{"file": str(path).split("KOST-CTM-ManuscriptDraft-v1/")[-1]} for path in TABLES_DIR.glob("*.md")],
        {"file": "reports/input_resource_audit.json"},
        {"file": "reports/manuscript_consistency_check.json"},
        {"file": "reports/manuscript_draft_report.md"},
    ]
    manual_recs = [
        "Replace citation placeholders with real references.",
        "Tighten introduction prose for target venue length.",
        "Add dataset description details from the project protocol if a venue requires full dataset provenance.",
        "Keep current-protocol and fresh-validation caveats in the abstract and limitations.",
    ]
    payload = {
        "generated_files": generated,
        "sections_generated": sections,
        "consistency_check": consistency,
        "missing_sources": missing_sources,
        "claim_safety": {
            "deploy_ready_claim": False,
            "fresh_validation_required": True,
            "forbidden_failures": consistency.get("forbidden_failures", []),
        },
        "next_manual_editing_recommendations": manual_recs,
    }
    report = f"""# Manuscript Draft Report

## Generated Files

{markdown_table(generated)}

## Tables

{markdown_table(table_rows)}

## Consistency Check

- canonical_metrics_consistent: {consistency.get('canonical_metrics_consistent')}
- forbidden_deploy_ready_wording: {consistency.get('forbidden_deploy_ready_wording')}
- fresh_validation_caveat_present: {consistency.get('fresh_validation_caveat_present')}
- strict_reject_caveat_present: {consistency.get('strict_reject_caveat_present')}

## Missing Sources

{missing_sources}

## Claim Safety

- deploy-ready claim: false
- fresh validation required: true

## Next Manual Editing Recommendations

{markdown_table([{'recommendation': item} for item in manual_recs])}
"""
    write_text(REPORTS_DIR / "manuscript_draft_report.md", report)
    return payload
