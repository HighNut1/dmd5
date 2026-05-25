"""Attribution for the zNorm/T11 threshold-transfer failure."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import FINAL_METHOD, ROOT, WEEK2, far_frr_similarity, read_json, scores_from_csv, split_score_summary, write_csv, write_json


def _t11(scores: np.ndarray, labels: np.ndarray, target_far: float = 0.010) -> float:
    impostor = np.sort(scores[labels == 0])
    if impostor.size == 0:
        return float("nan")
    # Similarity score: FAR=P(impostor>=threshold). Target 1% means threshold
    # near the 99th percentile of impostor scores.
    return float(np.quantile(impostor, 1.0 - target_far, method="lower"))


def _load(split: str) -> tuple[np.ndarray, np.ndarray]:
    data = scores_from_csv(WEEK2 / "results" / FINAL_METHOD / f"fresh_scores_{split}.csv")
    return data["scores"], data["labels"]


def run() -> dict[str, Any]:
    threshold = float(read_json(WEEK2 / "results" / FINAL_METHOD / "fresh_threshold.json", {})["fresh_T11_threshold"])
    cal_scores, cal_labels = _load("calibration")
    val_scores, val_labels = _load("validation")
    final_scores, final_labels = _load("final_test")
    dev_scores = np.concatenate([cal_scores, val_scores])
    dev_labels = np.concatenate([cal_labels, val_labels])
    cal_t = _t11(cal_scores, cal_labels)
    val_t = _t11(val_scores, val_labels)
    dev_t = _t11(dev_scores, dev_labels)
    final_summary = split_score_summary(WEEK2 / "results" / FINAL_METHOD / "fresh_scores_final_test.csv")
    final_optimal = final_summary["eer_threshold"]
    final_far, final_frr, balanced = far_frr_similarity(final_scores, final_labels, threshold)
    dev_far, dev_frr, _ = far_frr_similarity(dev_scores, dev_labels, threshold)
    genuine = final_scores[final_labels == 1]
    impostor = final_scores[final_labels == 0]
    rows = []
    for name, scores, labels, th in (
        ("calibration", cal_scores, cal_labels, threshold),
        ("validation", val_scores, val_labels, threshold),
        ("calibration_plus_validation", dev_scores, dev_labels, threshold),
        ("final_test", final_scores, final_labels, threshold),
    ):
        far, frr, bal = far_frr_similarity(scores, labels, th)
        rows.append({"split": name, "threshold": th, "far": far, "frr": frr, "balanced": bal})
    write_csv(ROOT / "results/threshold_failure_summary.csv", rows, ["split", "threshold", "far", "frr", "balanced"])
    plot_rows = []
    for split in ("calibration", "validation", "final_test"):
        scores, labels = _load(split)
        for score, label in zip(scores, labels):
            plot_rows.append({"split": split, "label": int(label), "score": float(score), "fresh_T11_threshold": threshold})
    write_csv(ROOT / "figures_data/threshold_failure_plot_data.csv", plot_rows, ["split", "label", "score", "fresh_T11_threshold"])
    payload: dict[str, Any] = {
        "fresh_EER": final_summary["eer"],
        "fresh_T11_threshold": threshold,
        "fresh_dev_FAR": dev_far,
        "fresh_dev_FRR": dev_frr,
        "fresh_final_FAR": final_far,
        "fresh_final_FRR": final_frr,
        "fresh_balanced_error": balanced,
        "target_far": 0.010,
        "final_optimal_threshold_diagnostic_only": final_optimal,
        "threshold_gap_T11_minus_final_EER_threshold": float(threshold - final_optimal) if final_optimal is not None else None,
        "calibration_only_T11_threshold_diagnostic": cal_t,
        "validation_only_T11_threshold_diagnostic": val_t,
        "dev_T11_threshold_recomputed_diagnostic": dev_t,
        "calibration_vs_validation_threshold_gap": float(cal_t - val_t),
        "final_genuine_count": int(genuine.size),
        "final_genuine_accepted_count_score_ge_threshold": int(np.sum(genuine >= threshold)),
        "final_genuine_rejected_count_score_lt_threshold": int(np.sum(genuine < threshold)),
        "final_impostor_count": int(impostor.size),
        "final_impostor_false_accept_count_score_ge_threshold": int(np.sum(impostor >= threshold)),
        "final_impostor_rejected_count_score_lt_threshold": int(np.sum(impostor < threshold)),
        "why_FRR_is_high": "The T11 impostor-tail threshold sits above a large fraction of final genuine scores; it preserves a low FAR but rejects many genuine pairs.",
        "zNorm_cohort_distribution_shift": "possible: calibration/validation impostor-tail threshold is conservative under this finger-disjoint fresh split",
        "threshold_failure_confirmed": balanced is not None and balanced > 0.08,
        "future_protocol_ideas_not_evaluated": [
            "quality-aware calibration",
            "more diverse calibration cohort",
            "pre-registered alternative operating points",
        ],
    }
    write_json(ROOT / "results/threshold_failure_audit.json", payload)
    return payload
