"""Observed DB1 final diagnostic evaluation for registered candidates."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, candidate_specs, eer, write_csv, write_json
from .score_component_builder import far_frr_with_thresholds, fit_threshold, score_candidate, thresholds_for_eval


def _eval_candidate(spec) -> dict[str, Any]:
    fit_split = "calval"
    threshold = fit_threshold(spec, fit_split)
    final_result = score_candidate(spec, fit_split, "final_test")
    thresholds = thresholds_for_eval(threshold, final_result["active_overlap"])
    far, frr, balanced = far_frr_with_thresholds(final_result["scores"], final_result["labels"], thresholds)
    diag_eer, diag_eer_threshold = eer(final_result["scores"], final_result["labels"])
    allpairs_result = score_candidate(spec, fit_split, "final_allpairs")
    allpairs_eer, _ = eer(allpairs_result["scores"], allpairs_result["labels"])
    return {
        "candidate": spec.candidate,
        "db1_diag_eer": diag_eer,
        "db1_diag_far": far,
        "db1_diag_frr": frr,
        "db1_diag_balanced": balanced,
        "db1_diag_allpairs": allpairs_eer,
        "db1_diag_eer_threshold": diag_eer_threshold,
        "threshold_payload": threshold,
        "diagnostic_only": True,
        "fitted_on": "DB1 calibration+validation only",
        "DB1_final_used_for_fitting": False,
    }


def run() -> dict[str, Any]:
    evals = [_eval_candidate(spec) for spec in candidate_specs()]
    c0 = next(x for x in evals if x["candidate"] == "C0_original_KOST_KG_zNorm_T11")
    c0_bal = float(c0["db1_diag_balanced"])
    rows = []
    for item in evals:
        improvement = c0_bal - float(item["db1_diag_balanced"])
        rows.append(
            {
                "candidate": item["candidate"],
                "db1_diag_eer": item["db1_diag_eer"],
                "db1_diag_far": item["db1_diag_far"],
                "db1_diag_frr": item["db1_diag_frr"],
                "db1_diag_balanced": item["db1_diag_balanced"],
                "db1_diag_allpairs": item["db1_diag_allpairs"],
                "improvement_vs_C0": improvement,
                "diagnostic_only": True,
            }
        )
        item["improvement_vs_C0"] = improvement
    rows.sort(key=lambda r: (float(r["db1_diag_balanced"]) if np.isfinite(float(r["db1_diag_balanced"])) else float("inf")))
    fieldnames = [
        "candidate",
        "db1_diag_eer",
        "db1_diag_far",
        "db1_diag_frr",
        "db1_diag_balanced",
        "db1_diag_allpairs",
        "improvement_vs_C0",
        "diagnostic_only",
    ]
    write_csv(ROOT / "results/week3c_db1_diagnostic_eval_summary.csv", rows, fieldnames)
    payload = {
        "diagnostic_only": True,
        "DB1_status": "diagnostic_observed_not_fresh",
        "DB1_final_used_for_selection": False,
        "DB2_used": False,
        "evaluations": {x["candidate"]: x for x in evals},
        "best_by_balanced": rows[0]["candidate"] if rows else None,
    }
    write_json(ROOT / "results/week3c_db1_diagnostic_eval_details.json", payload)
    return payload
