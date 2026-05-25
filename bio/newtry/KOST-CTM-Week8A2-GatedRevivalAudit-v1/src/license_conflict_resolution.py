"""License conflict resolution rules and candidate audit."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_json, write_text


def run(candidates: list[dict[str, Any]], license_audit: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    rules = [
        "README / paper / model card / LICENSE conflicts are interpreted by the strictest applicable restriction.",
        "Repo code license does not automatically approve weights, data, or generated samples.",
        "Unknown or no-license defaults to rejected_by_default.",
        "Non-commercial/research-only requires separate explicit approval and does not enter the permissive gate.",
        "LGPL defaults to external library/tool use only; no vendoring or source modification unless separately approved.",
    ]
    rows = []
    for c in candidates:
        expected = str(c.get("expected_license", ""))
        low = expected.lower()
        if "unknown" in low:
            resolution = "blocked_until_source_license_files_captured"
        elif "research" in low or "noncommercial" in low or "non-commercial" in low:
            resolution = "separate_approval_required"
        elif any(x in low for x in ["apache", "mit", "bsd", "lgpl"]):
            resolution = "manual_approval_possible_after_four_part_manifest"
        else:
            resolution = "manual_review_required"
        rows.append({"asset_name": c.get("asset_name", ""), "expected_license": expected, "conflict_resolution": resolution, "use_now": False})
    payload = {
        "license_conflict_resolution_written": True,
        "strictest_interpretation": True,
        "rules": rules,
        "candidate_conflict_audit": rows,
        "DB2_accessed": False,
        "external_download_performed": False,
    }
    write_json(ROOT / "results/license_conflict_audit.json", payload)
    table = markdown_table(["asset", "expected_license", "resolution", "use_now"], [[r["asset_name"], r["expected_license"], r["conflict_resolution"], r["use_now"]] for r in rows])
    write_text(ROOT / "reports/license_conflict_resolution.md", "# License Conflict Resolution\n\n" + "\n".join(f"- {r}" for r in rules) + "\n\n" + table + "\n")
    return payload
