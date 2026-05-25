"""Evaluate local-region aggregations with dev-only selection discipline."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import GLOBAL_C0_DEV_BALANCED, ROOT, eval_aggregation, write_csv
from .local_region_score_builder import AGGREGATIONS
from .prebinary_block_tokens import TOKEN_TYPES


def _eval_from_table(token_type: str, aggregation: str, fit_split: str, eval_split: str) -> dict[str, Any]:
    # Recompute from helper to keep threshold based on fit split, not on table leakage.
    return eval_aggregation(token_type, aggregation, fit_split, eval_split)


def run() -> dict[str, Any]:
    rows = []
    for token_type in TOKEN_TYPES:
        for aggregation in AGGREGATIONS:
            c2v = _eval_from_table(token_type, aggregation, "calibration", "validation")
            v2c = _eval_from_table(token_type, aggregation, "validation", "calibration")
            final = _eval_from_table(token_type, aggregation, "calval", "final_test")
            dev_eer = float(np.nanmean([c2v["eer"], v2c["eer"]]))
            dev_bal = float(np.nanmean([c2v["balanced"], v2c["balanced"]]))
            rows.append(
                {
                    "token_type": token_type,
                    "aggregation": aggregation,
                    "cal_eer": v2c["eer"],
                    "val_eer": c2v["eer"],
                    "val_balanced": c2v["balanced"],
                    "dev_eer": dev_eer,
                    "dev_far": float(np.nanmean([c2v["far"], v2c["far"]])),
                    "dev_frr": float(np.nanmean([c2v["frr"], v2c["frr"]])),
                    "dev_balanced": dev_bal,
                    "threshold_stability": abs(float(c2v["threshold"]) - float(v2c["threshold"])),
                    "final_diag_eer": final["eer"],
                    "final_diag_balanced": final["balanced"],
                    "improvement_vs_global_C0": GLOBAL_C0_DEV_BALANCED - dev_bal,
                    "stable": bool(np.isfinite(dev_bal)),
                    "final_diag_only": True,
                }
            )
    rows.sort(key=lambda r: (float(r["dev_balanced"]), float(r["dev_eer"])))
    fieldnames = [
        "token_type",
        "aggregation",
        "cal_eer",
        "val_eer",
        "val_balanced",
        "dev_eer",
        "dev_far",
        "dev_frr",
        "dev_balanced",
        "threshold_stability",
        "final_diag_eer",
        "final_diag_balanced",
        "improvement_vs_global_C0",
        "stable",
        "final_diag_only",
    ]
    write_csv(ROOT / "results/region_aggregation_oracle_summary.csv", rows, fieldnames)
    return {"best": rows[0] if rows else None}
