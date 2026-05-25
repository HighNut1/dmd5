"""Quality audit for generated samples, if any were produced."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json


def run(smoke_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    produced = [r for r in smoke_rows if str(r.get("smoke_run")).lower() == "true" and int(r.get("sample_count", 0) or 0) > 0]
    if not produced:
        rows.append(
            {
                "asset": "none",
                "sample_count": 0,
                "image_size_valid": "",
                "contrast_valid": "",
                "ridge_frequency_proxy": "",
                "duplicate_risk_proxy": "",
                "sanity": "not_run",
                "notes": "No sample smoke was run because gate/assets did not permit it.",
            }
        )
    fieldnames = ["asset", "sample_count", "image_size_valid", "contrast_valid", "ridge_frequency_proxy", "duplicate_risk_proxy", "sanity", "notes"]
    write_csv(ROOT / "results/sample_quality_audit.csv", rows, fieldnames)
    write_json(ROOT / "results/sample_quality_audit.json", {"assets": rows, "count": len(rows), "DB2_accessed": False})
    return rows
