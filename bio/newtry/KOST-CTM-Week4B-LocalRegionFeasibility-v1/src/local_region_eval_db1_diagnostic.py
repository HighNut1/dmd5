"""Summarize DB1 final diagnostic-only local-region results."""

from __future__ import annotations

from typing import Any

from . import GLOBAL_C0_DIAG_BALANCED, ROOT, read_csv_dicts, write_csv


def run() -> dict[str, Any]:
    rows = []
    for r in read_csv_dicts(ROOT / "results/region_aggregation_oracle_summary.csv"):
        bal = float(r["final_diag_balanced"])
        rows.append(
            {
                "token_type": r["token_type"],
                "aggregation": r["aggregation"],
                "db1_diag_eer": r["final_diag_eer"],
                "db1_diag_far": "",
                "db1_diag_frr": "",
                "db1_diag_balanced": r["final_diag_balanced"],
                "improvement_vs_global_C0": GLOBAL_C0_DIAG_BALANCED - bal,
                "diagnostic_only": True,
            }
        )
    rows.sort(key=lambda x: (float(x["db1_diag_balanced"]), float(x["db1_diag_eer"])))
    write_csv(ROOT / "results/local_region_db1_diagnostic_summary.csv", rows, ["token_type", "aggregation", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "improvement_vs_global_C0", "diagnostic_only"])
    return {"best": rows[0] if rows else None}
