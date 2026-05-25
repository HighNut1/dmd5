"""Summarize lightweight upstream rescue oracle upper bounds."""

from __future__ import annotations

from typing import Any

from . import ROOT, as_float, read_csv_dicts, write_csv, write_json


SOURCE_FILES = [
    ("full1024_vs_selected", "results/full1024_vs_selected_summary.csv"),
    ("fusion_weight", "results/fusion_weight_oracle_summary.csv"),
    ("active_threshold", "results/active_threshold_oracle_summary.csv"),
    ("per_dim_weight", "results/per_dim_weight_oracle_summary.csv"),
    ("selected_dim_rerank", "results/selected_dim_rerank_oracle_summary.csv"),
    ("feature_calibration", "results/feature_calibration_oracle_summary.csv"),
]


def _row_label(family: str, row: dict[str, str]) -> str:
    parts = [family]
    for key in ("space", "score_type", "soft_weight", "tau", "mode", "scheme", "K", "method"):
        if row.get(key, "") != "":
            parts.append(f"{key}={row[key]}")
    return ";".join(parts)


def _c0() -> dict[str, float]:
    rows = read_csv_dicts(ROOT.parents[0] / "KOST-CTM-Week3C-DomainRobustDev-v1/results/week3c_dev_eval_summary.csv")
    # Fallback to local relative from BIO root layout if ROOT.parents[0] is not newtry.
    if not rows:
        rows = read_csv_dicts(ROOT / "../KOST-CTM-Week3C-DomainRobustDev-v1/results/week3c_dev_eval_summary.csv")
    for r in rows:
        if r.get("candidate") == "C0_original_KOST_KG_zNorm_T11":
            return {"dev_balanced": as_float(r["dev_balanced_mean"]), "dev_eer": as_float(r["dev_eer_mean"])}
    return {"dev_balanced": 0.22497947454844008, "dev_eer": 0.11011519909688014}


def run() -> dict[str, Any]:
    candidates = []
    for family, relpath in SOURCE_FILES:
        for row in read_csv_dicts(ROOT / relpath):
            dev_balanced = as_float(row.get("dev_balanced", row.get("val_balanced", "")))
            dev_eer = as_float(row.get("dev_eer", row.get("val_eer", "")))
            if not (dev_balanced == dev_balanced):
                continue
            candidates.append(
                {
                    "method_family": family,
                    "label": _row_label(family, row),
                    "validation_eer": dev_eer,
                    "validation_balanced": dev_balanced,
                    "final_diagnostic_eer": as_float(row.get("final_diag_eer", "")),
                    "final_diagnostic_balanced": as_float(row.get("final_diag_balanced", "")),
                }
            )
    candidates.sort(key=lambda r: (r["validation_balanced"], r["validation_eer"]))
    best = candidates[0] if candidates else {}
    c0 = _c0()
    gain = c0["dev_balanced"] - best.get("validation_balanced", c0["dev_balanced"])
    rel_gain = gain / c0["dev_balanced"] if c0["dev_balanced"] > 0 else 0.0
    eer_gain = c0["dev_eer"] - best.get("validation_eer", c0["dev_eer"])
    potential = bool((gain >= 0.05 or rel_gain >= 0.20) and eer_gain > 0)
    slight_potential = bool(gain >= 0.01 or rel_gain >= 0.05)
    payload: dict[str, Any] = {
        "best_method_family": best.get("method_family"),
        "best_label": best.get("label"),
        "best_validation_eer": best.get("validation_eer"),
        "best_validation_balanced": best.get("validation_balanced"),
        "best_final_diagnostic_eer": best.get("final_diagnostic_eer"),
        "best_final_diagnostic_balanced": best.get("final_diagnostic_balanced"),
        "week3c_C0_dev_eer": c0["dev_eer"],
        "week3c_C0_dev_balanced": c0["dev_balanced"],
        "improvement_vs_week3c_C0_dev": gain,
        "relative_improvement_vs_week3c_C0_dev": rel_gain,
        "eer_improvement_vs_week3c_C0_dev": eer_gain,
        "score_level_rescue_potential": potential,
        "lightweight_oracle_slight_potential": slight_potential,
        "reason": "requires >=0.05 absolute or >=20% relative dev balanced improvement plus EER improvement",
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/week4a_oracle_upper_bound_summary.json", payload)
    write_csv(ROOT / "results/week4a_oracle_upper_bound_summary.csv", [payload], list(payload.keys()))
    return payload
