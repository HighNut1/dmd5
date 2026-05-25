"""Build release scope matrix."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_json, write_text

SCOPES = ["internal_only", "paper_only", "reproducible_no_bundle", "redistributable"]


def run(candidates: list[dict[str, Any]], privacy: dict[str, Any]) -> dict[str, Any]:
    rows = [
        {"item": "current/DB1 biometric images", "release_scope": "internal_only", "reason": "real biometric data; no external upload or bundle"},
        {"item": "P1 frozen anchor metrics", "release_scope": "paper_only", "reason": "aggregate metrics only"},
        {"item": "Week8A2 audit code/configs", "release_scope": "reproducible_no_bundle", "reason": "no external assets bundled"},
        {"item": "approved external assets", "release_scope": "internal_only", "reason": "none approved yet; release requires explicit permission"},
    ]
    for c in candidates:
        rows.append({"item": c.get("asset_name", ""), "release_scope": "internal_only", "reason": "candidate only; not downloaded, approved, or redistributable"})
    payload = {"release_scope_matrix_written": True, "release_scope_enum": SCOPES, "matrix": rows, "redistributable_items": [], "DB2_accessed": False}
    write_json(ROOT / "results/release_scope_matrix.json", payload)
    table = markdown_table(["item", "release_scope", "reason"], [[r["item"], r["release_scope"], r["reason"]] for r in rows])
    write_text(ROOT / "reports/release_scope_matrix.md", "# Release Scope Matrix\n\n" + table + "\n")
    return payload
