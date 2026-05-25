"""Development-only evaluation for local descriptor scores."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ROOT, eer_from_scores, far_frr_balanced, labels_scores, read_csv_dicts, robust_location_scale, write_csv
from .local_score_builder import LOCAL_SCORE_NAMES


def _score_names(rows: list[dict[str, str]]) -> list[str]:
    names = [n for n in LOCAL_SCORE_NAMES + ["global_KOST"] if rows and n in rows[0]]
    return names


def _cross_eval(cal_rows: list[dict[str, str]], val_rows: list[dict[str, str]], score: str) -> dict[str, Any]:
    cal_scores, cal_labels = labels_scores(cal_rows, score)
    val_scores, val_labels = labels_scores(val_rows, score)
    union_scores = np.concatenate([cal_scores, val_scores]) if len(cal_scores) or len(val_scores) else np.asarray([])
    union_labels = np.concatenate([cal_labels, val_labels]) if len(cal_labels) or len(val_labels) else np.asarray([])
    dev_eer, dev_threshold = eer_from_scores(union_scores, union_labels)
    _, t_cal = eer_from_scores(cal_scores, cal_labels)
    _, t_val = eer_from_scores(val_scores, val_labels)
    far_v, frr_v, bal_v = far_frr_balanced(val_scores, val_labels, t_cal)
    far_c, frr_c, bal_c = far_frr_balanced(cal_scores, cal_labels, t_val)
    far = float(np.nanmean([far_v, far_c]))
    frr = float(np.nanmean([frr_v, frr_c]))
    bal = float(np.nanmean([bal_v, bal_c]))
    _, scale = robust_location_scale(union_scores)
    stability = abs(t_cal - t_val) / max(scale, 1e-9) if math.isfinite(t_cal) and math.isfinite(t_val) else math.nan
    stable = bool(
        len(union_scores) >= 100
        and math.isfinite(dev_eer)
        and math.isfinite(bal)
        and math.isfinite(stability)
        and stability <= 1.5
    )
    notes = "calibration_threshold_to_validation_and_reverse"
    if not stable:
        notes += "; unstable_or_insufficient"
    return {
        "score_name": score,
        "dev_eer": dev_eer,
        "dev_far": far,
        "dev_frr": frr,
        "dev_balanced": bal,
        "dev_threshold": dev_threshold,
        "calibration_eer_threshold": t_cal,
        "validation_eer_threshold": t_val,
        "threshold_stability": stability,
        "num_valid_pairs": int(len(union_scores)),
        "stable": stable,
        "notes": notes,
    }


def run(config: dict[str, Any]) -> list[dict[str, Any]]:
    cal = read_csv_dicts(ROOT / "local_scores/local_scores_calibration.csv")
    val = read_csv_dicts(ROOT / "local_scores/local_scores_validation.csv")
    names = _score_names(cal)
    rows = [_cross_eval(cal, val, score) for score in names]
    fieldnames = [
        "score_name",
        "dev_eer",
        "dev_far",
        "dev_frr",
        "dev_balanced",
        "dev_threshold",
        "calibration_eer_threshold",
        "validation_eer_threshold",
        "threshold_stability",
        "num_valid_pairs",
        "stable",
        "notes",
    ]
    write_csv(ROOT / "results/week6a_dev_eval_summary.csv", rows, fieldnames)
    return rows

