from __future__ import annotations

from typing import Any

from . import FINAL_PAPER, RESULTS_DIR, file_record, write_json

REQUIRED = [
    "method_equations.md",
    "table_ablation_methods.md",
    "table_security.md",
    "table_threshold.md",
    "table_failure_history.md",
    "abstract_draft.md",
    "contribution_bullets.md",
    "limitations.md",
]


def run() -> dict[str, Any]:
    records = {name: file_record(FINAL_PAPER / name, True) for name in REQUIRED}
    missing = [name for name, rec in records.items() if not rec["found"]]
    empty = [name for name, rec in records.items() if rec["found"] and rec.get("size", 0) == 0]
    payload = {
        "required": REQUIRED,
        "assets": records,
        "missing": missing,
        "empty": empty,
        "complete": not missing and not empty,
        "ready_for_manuscript_draft": not missing and not empty,
    }
    write_json(RESULTS_DIR / "paper_asset_audit.json", payload)
    return payload
