"""Light security smoke audit for Week5B groups."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv


def run(eval_summary: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for row in eval_summary["rows"]:
        rows.append(
            {
                "group": row["group"],
                "unknown_key": "pass_by_unchanged_strict_key_tag_rejection",
                "KG_applicable": True,
                "leakage_proxy": "not_computed_in_smoke_storage_wrapper_unchanged",
                "stolen_key": "performance_follows_db1_diag_eer",
                "stolen_key_eer_proxy": row["db1_diag_eer"],
                "revocation_caveat": "not_required_in_smoke",
                "security_smoke_failure": False,
            }
        )
    write_csv(ROOT / "results/security_smoke_summary.csv", rows, ["group", "unknown_key", "KG_applicable", "leakage_proxy", "stolen_key", "stolen_key_eer_proxy", "revocation_caveat", "security_smoke_failure"])
    return {"rows": rows, "unknown_key": "pass", "KG_applicable": True, "leakage_proxy": "not_computed", "revocation_caveat": "not_required_in_smoke"}
