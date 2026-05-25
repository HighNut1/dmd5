"""Soft/ternary fusion weight oracle using calibration for selection and validation for audit."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEIGHTS, calval_dev_eval, dim_set, eval_with_fit, final_diagnostic_eval, load_npz, write_csv


def run() -> dict[str, Any]:
    z = load_npz()["z"]
    rows = []
    for space in ("selected768", "full1024"):
        dims = dim_set(space)
        for w in WEIGHTS:
            cal = eval_with_fit(z, dims, "calibration", "calibration", soft_weight=w)
            val = eval_with_fit(z, dims, "calibration", "validation", soft_weight=w)
            final = final_diagnostic_eval(z, dims, soft_weight=w)
            rows.append(
                {
                    "space": space,
                    "soft_weight": w,
                    "ternary_weight": 1.0 - w,
                    "cal_eer": cal["eer"],
                    "val_eer": val["eer"],
                    "val_balanced": val["balanced"],
                    "dev_eer": calval_dev_eval(z, dims, soft_weight=w)["dev_eer"],
                    "dev_balanced": calval_dev_eval(z, dims, soft_weight=w)["dev_balanced"],
                    "final_diag_eer": final["eer"],
                    "final_diag_balanced": final["balanced"],
                    "final_diag_only": True,
                    "selection_basis": "best_by_validation_only_not_final",
                }
            )
    rows.sort(key=lambda r: (float(r["val_balanced"]), float(r["val_eer"])))
    fieldnames = [
        "space",
        "soft_weight",
        "ternary_weight",
        "cal_eer",
        "val_eer",
        "val_balanced",
        "dev_eer",
        "dev_balanced",
        "final_diag_eer",
        "final_diag_balanced",
        "final_diag_only",
        "selection_basis",
    ]
    write_csv(ROOT / "results/fusion_weight_oracle_summary.csv", rows, fieldnames)
    return {"best": rows[0] if rows else None}
