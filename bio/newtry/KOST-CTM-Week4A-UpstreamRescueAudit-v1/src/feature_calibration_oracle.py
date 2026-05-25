"""Simple prebinary feature calibration oracle."""

from __future__ import annotations

from typing import Any

from . import ROOT, calval_dev_eval, dim_set, final_diagnostic_eval, load_npz, write_csv, write_json


def run() -> dict[str, Any]:
    z = load_npz()["z"]
    dims = dim_set("selected768")
    candidates: list[tuple[str, str, float]] = [
        ("Z0_none", "none", 1.0),
        ("Z1_global_zscore", "zscore", 1.0),
        ("Z2_median_iqr", "iqr", 1.0),
        ("Z3_clip_p1p99_zscore", "clip_zscore", 1.0),
    ]
    for alpha in (0.5, 0.75, 1.0, 1.25, 1.5):
        candidates.append((f"Z4_temperature_alpha_{alpha}", "none", alpha))
    rows = []
    manifest: dict[str, Any] = {
        "fit_data": "DB1 calibration/validation only depending on direction; final diagnostic never used for fitting",
        "DB1_final_used_for_fitting": False,
        "DB2_accessed": False,
        "candidates": [],
    }
    for name, method, alpha in candidates:
        zz = z * alpha
        dev = calval_dev_eval(zz, dims, calibration=method)
        final = final_diagnostic_eval(zz, dims, calibration=method)
        row = {
            "method": name,
            "calibration": method,
            "alpha": alpha,
            "val_eer": dev["cal_to_val"]["eer"],
            "val_balanced": dev["cal_to_val"]["balanced"],
            "dev_eer": dev["dev_eer"],
            "dev_balanced": dev["dev_balanced"],
            "final_diag_eer": final["eer"],
            "final_diag_balanced": final["balanced"],
            "stable": bool(dev["threshold_stability"] < 2.5),
            "final_diag_only": True,
        }
        rows.append(row)
        manifest["candidates"].append(row)
    rows.sort(key=lambda r: (float(r["dev_balanced"]), float(r["dev_eer"])))
    fieldnames = ["method", "calibration", "alpha", "val_eer", "val_balanced", "dev_eer", "dev_balanced", "final_diag_eer", "final_diag_balanced", "stable", "final_diag_only"]
    write_csv(ROOT / "results/feature_calibration_oracle_summary.csv", rows, fieldnames)
    write_json(ROOT / "results/feature_calibration_manifest.json", manifest)
    return {"best": rows[0] if rows else None}
