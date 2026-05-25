"""Fresh subgroup stability summary."""

from __future__ import annotations

from collections import Counter
from typing import Any

from . import ROOT, read_csv_dicts, write_csv, write_text


def run() -> dict[str, Any]:
    rows = read_csv_dicts(ROOT / "results/fresh_split_manifest.csv")
    counts = Counter(r["finger_id"] for r in rows)
    out = [
        {
            "subgroup": finger,
            "n": n,
            "warning": n < 8,
            "notes": "finger-level sample size warning only; no demographic claim",
        }
        for finger, n in sorted(counts.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0])
    ]
    write_csv(ROOT / "results/fresh_subgroup_stability.csv", out, ["subgroup", "n", "warning", "notes"])
    warnings = sum(1 for r in out if r["warning"])
    write_text(ROOT / "reports/fresh_subgroup_stability.md", f"# Fresh Subgroup Stability\n\nFinger subgroup rows: {len(out)}\n\nWarnings: {warnings}")
    return {"subgroup_rows": len(out), "warnings": warnings}
