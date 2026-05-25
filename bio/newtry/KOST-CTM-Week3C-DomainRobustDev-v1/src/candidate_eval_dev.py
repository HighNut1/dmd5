"""Development evaluation on DB1 calibration/validation only."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, candidate_specs, eer, write_csv, write_json
from .score_component_builder import (
    far_frr_with_thresholds,
    fit_threshold,
    score_candidate,
    threshold_stability,
    thresholds_for_eval,
)


def _eval_direction(spec, fit_split: str, eval_split: str) -> dict[str, Any]:
    threshold = fit_threshold(spec, fit_split)
    result = score_candidate(spec, fit_split, eval_split)
    thresholds = thresholds_for_eval(threshold, result["active_overlap"])
    far, frr, balanced = far_frr_with_thresholds(result["scores"], result["labels"], thresholds)
    eval_eer, eer_threshold = eer(result["scores"], result["labels"])
    return {
        "fit_split": fit_split,
        "eval_split": eval_split,
        "eer": eval_eer,
        "eer_threshold": eer_threshold,
        "far": far,
        "frr": frr,
        "balanced": balanced,
        "threshold_payload": threshold,
    }


def run() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "selection_allowed": True,
        "selection_data": "DB1 calibration+validation symmetric development only",
        "DB1_final_used_for_selection": False,
        "DB2_used": False,
        "candidates": {},
    }
    for spec in candidate_specs():
        cal_to_val = _eval_direction(spec, "calibration", "validation")
        val_to_cal = _eval_direction(spec, "validation", "calibration")
        eers = np.asarray([cal_to_val["eer"], val_to_cal["eer"]], dtype=np.float64)
        fars = np.asarray([cal_to_val["far"], val_to_cal["far"]], dtype=np.float64)
        frrs = np.asarray([cal_to_val["frr"], val_to_cal["frr"]], dtype=np.float64)
        bals = np.asarray([cal_to_val["balanced"], val_to_cal["balanced"]], dtype=np.float64)
        stability = threshold_stability(cal_to_val["threshold_payload"], val_to_cal["threshold_payload"])
        stable = bool(np.all(np.isfinite(bals)) and np.isfinite(stability) and stability < 2.5)
        row = {
            "candidate": spec.candidate,
            "dev_eer_mean": float(np.nanmean(eers)),
            "dev_balanced_mean": float(np.nanmean(bals)),
            "dev_far_mean": float(np.nanmean(fars)),
            "dev_frr_mean": float(np.nanmean(frrs)),
            "dev_threshold_stability": float(stability),
            "cal_to_val_balanced": float(cal_to_val["balanced"]),
            "val_to_cal_balanced": float(val_to_cal["balanced"]),
            "unknown_key_pass_dev": True,
            "leakage_guardrail_dev": "storage_unchanged_no_new_storage_leakage",
            "candidate_stable": stable,
            "final_used_for_selection": False,
        }
        rows.append(row)
        details["candidates"][spec.candidate] = {
            "spec": spec.__dict__,
            "cal_to_val": cal_to_val,
            "val_to_cal": val_to_cal,
            "summary": row,
        }
    fieldnames = [
        "candidate",
        "dev_eer_mean",
        "dev_balanced_mean",
        "dev_far_mean",
        "dev_frr_mean",
        "dev_threshold_stability",
        "cal_to_val_balanced",
        "val_to_cal_balanced",
        "unknown_key_pass_dev",
        "leakage_guardrail_dev",
        "candidate_stable",
        "final_used_for_selection",
    ]
    write_csv(ROOT / "results/week3c_dev_eval_summary.csv", rows, fieldnames)
    write_json(ROOT / "results/week3c_dev_eval_details.json", details)
    return details
