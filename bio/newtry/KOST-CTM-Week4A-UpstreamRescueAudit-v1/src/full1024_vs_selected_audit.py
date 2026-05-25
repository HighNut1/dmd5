"""Compare full1024, selected768, and non-selected feature spaces."""

from __future__ import annotations

from typing import Any

from . import ROOT, calval_dev_eval, dim_set, eval_with_fit, final_diagnostic_eval, load_npz, write_csv, write_json


SCORE_TYPES = {
    "soft": 1.0,
    "ternary": 0.0,
    "fusion": 0.05,
}


def run() -> dict[str, Any]:
    z = load_npz()["z"]
    rows = []
    details: dict[str, Any] = {"DB1_final_used_for_selection": False, "DB2_accessed": False, "rows": []}
    for space in ("full1024", "selected768", "nonselected256", "selected_plus_nonselected"):
        dims = dim_set(space)
        for score_type, soft_weight in SCORE_TYPES.items():
            cal = eval_with_fit(z, dims, "calibration", "calibration", soft_weight=soft_weight)
            dev = calval_dev_eval(z, dims, soft_weight=soft_weight)
            final = final_diagnostic_eval(z, dims, soft_weight=soft_weight)
            row = {
                "space": space,
                "score_type": score_type,
                "dims": int(dims.size),
                "cal_eer": cal["eer"],
                "validation_eer": dev["cal_to_val"]["eer"],
                "val_eer": dev["cal_to_val"]["eer"],
                "val_balanced": dev["cal_to_val"]["balanced"],
                "dev_eer": dev["dev_eer"],
                "dev_balanced": dev["dev_balanced"],
                "final_diag_eer": final["eer"],
                "final_diag_balanced": final["balanced"],
                "final_diag_only": True,
            }
            rows.append(row)
            details["rows"].append(row)
    fieldnames = [
        "space",
        "score_type",
        "dims",
        "cal_eer",
        "validation_eer",
        "val_eer",
        "val_balanced",
        "dev_eer",
        "dev_balanced",
        "final_diag_eer",
        "final_diag_balanced",
        "final_diag_only",
    ]
    write_csv(ROOT / "results/full1024_vs_selected_summary.csv", rows, fieldnames)
    write_json(ROOT / "results/full1024_vs_selected_audit.json", details)
    return details
