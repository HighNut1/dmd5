"""Collect all oracle DB1 final diagnostic rows."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_csv_dicts, write_csv


SOURCES = [
    ("full1024_vs_selected", "results/full1024_vs_selected_summary.csv"),
    ("fusion_weight", "results/fusion_weight_oracle_summary.csv"),
    ("active_threshold", "results/active_threshold_oracle_summary.csv"),
    ("per_dim_weight", "results/per_dim_weight_oracle_summary.csv"),
    ("selected_dim_rerank", "results/selected_dim_rerank_oracle_summary.csv"),
    ("feature_calibration", "results/feature_calibration_oracle_summary.csv"),
]


def run() -> dict[str, Any]:
    rows = []
    for family, relpath in SOURCES:
        for row in read_csv_dicts(ROOT / relpath):
            if "final_diag_eer" not in row:
                continue
            label_parts = [family]
            for key in ("space", "score_type", "soft_weight", "tau", "mode", "scheme", "K", "method"):
                if row.get(key, "") != "":
                    label_parts.append(f"{key}={row[key]}")
            rows.append(
                {
                    "method_family": family,
                    "oracle_label": ";".join(label_parts),
                    "dev_eer": row.get("dev_eer", ""),
                    "dev_balanced": row.get("dev_balanced", row.get("val_balanced", "")),
                    "final_diag_eer": row.get("final_diag_eer", ""),
                    "final_diag_balanced": row.get("final_diag_balanced", ""),
                    "observed_diagnostic_only": True,
                }
            )
    rows.sort(key=lambda r: float(r["final_diag_balanced"]) if r["final_diag_balanced"] not in ("", "None") else 999.0)
    write_csv(ROOT / "results/week4a_db1_diagnostic_oracle_summary.csv", rows, ["method_family", "oracle_label", "dev_eer", "dev_balanced", "final_diag_eer", "final_diag_balanced", "observed_diagnostic_only"])
    return {"num_rows": len(rows), "best": rows[0] if rows else None}
