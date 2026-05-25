"""Historical absolute anchor replay audit for Week7B."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ROOT, WEEK2, WEEK6A, eer_from_scores, far_frr_balanced, labels_scores, read_csv_dicts, write_json


def _lookup_week6a(score_name: str, path_name: str) -> dict[str, str] | None:
    for row in read_csv_dicts(WEEK6A / path_name):
        if row.get("score_name") == score_name:
            return row
    return None


def _official_metric() -> tuple[float, float, float]:
    cal = read_csv_dicts(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv")
    val = read_csv_dicts(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv")
    rows = cal + val
    scores, labels = labels_scores(rows)
    eer, threshold = eer_from_scores(scores, labels)
    _, _, balanced = far_frr_balanced(scores, labels, threshold)
    return eer, balanced, threshold


def run(config: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    week6a_dev = _lookup_week6a("global_KOST", "results/week6a_dev_eval_summary.csv")
    week6a_diag = _lookup_week6a("global_KOST", "results/week6a_db1_diagnostic_eval_summary.csv")
    anchor_missing = not bool(audit.get("historical_absolute_anchor_found"))
    if anchor_missing:
        payload = {
            "anchor_name": "P1_legacy_absolute_anchor_replay",
            "replay_success": False,
            "anchor_missing": True,
            "reason": "No Week6A global_KOST or Week2 KOST_KG score route found",
            "DB2_accessed": False,
        }
        write_json(ROOT / "results/absolute_anchor_replay_report.json", payload)
        return payload
    official_eer, official_balanced, official_threshold = _official_metric()
    dev_metric = float(week6a_dev.get("dev_balanced", official_balanced)) if week6a_dev else official_balanced
    diag_metric = float(week6a_diag.get("db1_diag_balanced", math.nan)) if week6a_diag else math.nan
    diag_eer = float(week6a_diag.get("db1_diag_eer", math.nan)) if week6a_diag else math.nan
    payload = {
        "anchor_name": "P1_legacy_absolute_anchor_replay",
        "anchor_source": "Week6A global_KOST summary; Week2 KOST_KG_H2_zNorm_T11_final score files checked",
        "replay_success": True,
        "anchor_missing": False,
        "anchor_dev_metric": dev_metric,
        "anchor_db1_diag_metric": diag_metric,
        "anchor_db1_diag_eer": diag_eer,
        "official_db1_cal_val_eer_recomputed": official_eer,
        "official_db1_cal_val_balanced_recomputed": official_balanced,
        "official_recomputed_threshold": official_threshold,
        "current_inner_available_for_anchor": False,
        "notes": "Historical anchor has DB1 official-dev/final scores, not current_inner scores; it is used only for absolute progress audit.",
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/absolute_anchor_replay_report.json", payload)
    return payload
