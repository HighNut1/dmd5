"""Active tau oracle using calibration/validation only for development assessment."""

from __future__ import annotations

from typing import Any

from . import ROOT, TAUS, calval_dev_eval, dim_set, eval_with_fit, final_diagnostic_eval, load_npz, read_csv_dicts, write_csv


def _best_cal_soft_weight() -> float:
    rows = read_csv_dicts(ROOT / "results/fusion_weight_oracle_summary.csv")
    selected = [r for r in rows if r.get("space") == "selected768"]
    if not selected:
        return 0.05
    best = min(selected, key=lambda r: float(r["cal_eer"]))
    return float(best["soft_weight"])


def run() -> dict[str, Any]:
    z = load_npz()["z"]
    dims = dim_set("selected768")
    best_w = _best_cal_soft_weight()
    rows = []
    for tau in TAUS:
        for mode, w in (("ternary_only", 0.0), ("fixed_0p05_0p95", 0.05), ("best_calibration_weight", best_w)):
            cal = eval_with_fit(z, dims, "calibration", "calibration", tau=tau, soft_weight=w)
            val = eval_with_fit(z, dims, "calibration", "validation", tau=tau, soft_weight=w)
            dev = calval_dev_eval(z, dims, tau=tau, soft_weight=w)
            final = final_diagnostic_eval(z, dims, tau=tau, soft_weight=w)
            rows.append(
                {
                    "tau": tau,
                    "mode": mode,
                    "soft_weight": w,
                    "cal_eer": cal["eer"],
                    "val_eer": val["eer"],
                    "val_balanced": val["balanced"],
                    "dev_eer": dev["dev_eer"],
                    "dev_balanced": dev["dev_balanced"],
                    "final_diag_eer": final["eer"],
                    "final_diag_balanced": final["balanced"],
                    "final_diag_only": True,
                }
            )
    rows.sort(key=lambda r: (float(r["val_balanced"]), float(r["val_eer"])))
    fieldnames = ["tau", "mode", "soft_weight", "cal_eer", "val_eer", "val_balanced", "dev_eer", "dev_balanced", "final_diag_eer", "final_diag_balanced", "final_diag_only"]
    write_csv(ROOT / "results/active_threshold_oracle_summary.csv", rows, fieldnames)
    return {"best": rows[0] if rows else None, "best_calibration_soft_weight": best_w}
