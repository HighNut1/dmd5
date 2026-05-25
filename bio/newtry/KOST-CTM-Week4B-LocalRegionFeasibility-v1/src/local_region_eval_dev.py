"""Summarize local-region dev evaluation."""

from __future__ import annotations

from typing import Any

from . import GLOBAL_C0_DEV_BALANCED, ROOT, read_csv_dicts, write_csv


def run() -> dict[str, Any]:
    rows = []
    for r in read_csv_dicts(ROOT / "results/region_aggregation_oracle_summary.csv"):
        rows.append(
            {
                "token_type": r["token_type"],
                "aggregation": r["aggregation"],
                "dev_eer": r["dev_eer"],
                "dev_far": r["dev_far"],
                "dev_frr": r["dev_frr"],
                "dev_balanced": r["dev_balanced"],
                "stability": r["threshold_stability"],
                "improvement_vs_global_C0": r["improvement_vs_global_C0"],
                "stable": r["stable"],
            }
        )
    rows.sort(key=lambda x: (float(x["dev_balanced"]), float(x["dev_eer"])))
    write_csv(ROOT / "results/local_region_dev_eval_summary.csv", rows, ["token_type", "aggregation", "dev_eer", "dev_far", "dev_frr", "dev_balanced", "stability", "improvement_vs_global_C0", "stable"])
    return {"best": rows[0] if rows else None}
