from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from . import CACHE_DIR, RESULTS_DIR, write_csv, write_json


EXPECTED_FINAL_EER = 0.06683087027914614
EXPECTED_ALLPAIRS_EER = 0.09102011494252873
EXPECTED_CALIBRATION_THRESHOLD = -3.942713499069214
EXPECTED_FINAL_OPTIMAL_THRESHOLD = -1.4001063108444214
EXPECTED_FROZEN_FINAL_FAR = 0.00016420361247947455
EXPECTED_FROZEN_FINAL_FRR = 0.9619047619047619


def teacher_score_path(split: str) -> Path:
    return CACHE_DIR / f"teacher_scores_{split}.csv"


def read_score_csv(path: Path) -> dict[str, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            labels.append(int(row["label"]))
            scores.append(float(row["fusion_score"]))
    return {
        "label": np.asarray(labels, dtype=np.int8),
        "score": np.asarray(scores, dtype=np.float32),
    }


def roc_metrics_from_distances(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    y_score = -scores
    fpr, tpr, thresholds = roc_curve(labels, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        "EER": float(fpr[idx]),
        "AUC": float(auc(fpr, tpr)),
        "threshold": float(-thresholds[idx]),
        "FAR_at_EER": float(fpr[idx]),
        "FRR_at_EER": float(fnr[idx]),
    }


def threshold_eval(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    pred_genuine = np.asarray(scores, dtype=np.float32) <= float(threshold)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = labels == 1
    impostor = labels == 0
    fa = int(np.sum(pred_genuine & impostor))
    fr = int(np.sum((~pred_genuine) & genuine))
    n_genuine = int(np.sum(genuine))
    n_impostor = int(np.sum(impostor))
    far = float(fa / max(1, n_impostor))
    frr = float(fr / max(1, n_genuine))
    return {
        "FAR_at_threshold": far,
        "FRR_at_threshold": frr,
        "balanced_error_at_threshold": float(0.5 * (far + frr)),
        "FAR_FRR_abs_gap": float(abs(far - frr)),
        "FA_count": fa,
        "FR_count": fr,
        "num_genuine": n_genuine,
        "num_impostor": n_impostor,
    }


def distribution_row(split: str, scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    metrics = roc_metrics_from_distances(scores, labels)
    return {
        "split": split,
        "genuine_mean": float(np.mean(genuine)),
        "genuine_std": float(np.std(genuine)),
        "genuine_p50": float(np.percentile(genuine, 50)),
        "genuine_p90": float(np.percentile(genuine, 90)),
        "genuine_p95": float(np.percentile(genuine, 95)),
        "genuine_p99": float(np.percentile(genuine, 99)),
        "impostor_mean": float(np.mean(impostor)),
        "impostor_std": float(np.std(impostor)),
        "impostor_p1": float(np.percentile(impostor, 1)),
        "impostor_p5": float(np.percentile(impostor, 5)),
        "impostor_p10": float(np.percentile(impostor, 10)),
        "impostor_p50": float(np.percentile(impostor, 50)),
        "margin_p1_p99": float(np.percentile(impostor, 1) - np.percentile(genuine, 99)),
        "AUC": metrics["AUC"],
        "EER": metrics["EER"],
        "threshold": metrics["threshold"],
        "num_genuine": int(genuine.size),
        "num_impostor": int(impostor.size),
    }


def reconstruct_threshold_boundary() -> dict[str, Any]:
    split_data = {
        split: read_score_csv(teacher_score_path(split))
        for split in ("calibration", "validation", "final_test", "final_allpairs")
        if teacher_score_path(split).exists()
    }
    distribution_rows = [
        distribution_row(split, data["score"], data["label"])
        for split, data in split_data.items()
        if split in {"calibration", "validation", "final_test"}
    ]
    write_csv(RESULTS_DIR / "teacher_split_distribution.csv", distribution_rows)

    split_metrics = {
        split: {
            **roc_metrics_from_distances(data["score"], data["label"]),
            "num_pairs": int(len(data["label"])),
            "num_genuine": int(np.sum(data["label"] == 1)),
            "num_impostor": int(np.sum(data["label"] == 0)),
        }
        for split, data in split_data.items()
    }

    frozen_rows: list[dict[str, Any]] = []
    if "final_test" in split_data:
        final_scores = split_data["final_test"]["score"]
        final_labels = split_data["final_test"]["label"]
        frozen_rows.append(
            {
                "threshold_source": "calibration",
                "threshold": EXPECTED_CALIBRATION_THRESHOLD,
                "threshold_gap_vs_final_optimal": float(abs(EXPECTED_CALIBRATION_THRESHOLD - split_metrics["final_test"]["threshold"])),
                **threshold_eval(final_scores, final_labels, EXPECTED_CALIBRATION_THRESHOLD),
            }
        )
    if "final_allpairs" in split_data:
        frozen_rows.append(
            {
                "threshold_source": "calibration",
                "eval_split": "final_allpairs",
                "threshold": EXPECTED_CALIBRATION_THRESHOLD,
                **threshold_eval(split_data["final_allpairs"]["score"], split_data["final_allpairs"]["label"], EXPECTED_CALIBRATION_THRESHOLD),
            }
        )
    write_csv(RESULTS_DIR / "frozen_threshold_recheck.csv", frozen_rows)

    final_eer = split_metrics.get("final_test", {}).get("EER")
    allpairs_eer = split_metrics.get("final_allpairs", {}).get("EER")
    frozen_primary = frozen_rows[0] if frozen_rows else {}
    final_diff = abs(float(final_eer) - EXPECTED_FINAL_EER) if final_eer is not None else None
    allpairs_diff = abs(float(allpairs_eer) - EXPECTED_ALLPAIRS_EER) if allpairs_eer is not None else None
    frozen_far_diff = abs(float(frozen_primary.get("FAR_at_threshold")) - EXPECTED_FROZEN_FINAL_FAR) if frozen_primary else None
    frozen_frr_diff = abs(float(frozen_primary.get("FRR_at_threshold")) - EXPECTED_FROZEN_FINAL_FRR) if frozen_primary else None
    final_threshold_diff = (
        abs(float(split_metrics["final_test"]["threshold"]) - EXPECTED_FINAL_OPTIMAL_THRESHOLD)
        if "final_test" in split_metrics
        else None
    )
    calibration_threshold_diff = (
        abs(float(split_metrics["calibration"]["threshold"]) - EXPECTED_CALIBRATION_THRESHOLD)
        if "calibration" in split_metrics
        else None
    )

    teacher_reconstruction_pass = bool(
        final_diff is not None
        and final_diff <= 1e-6
        and (allpairs_diff is None or allpairs_diff <= 1e-6)
        and frozen_far_diff is not None
        and frozen_far_diff <= 1e-6
        and frozen_frr_diff is not None
        and frozen_frr_diff <= 1e-6
    )
    threshold_failure_reproduced = bool(
        frozen_primary
        and float(frozen_primary["FRR_at_threshold"]) > 0.90
        and float(frozen_primary["FAR_at_threshold"]) < 0.001
    )
    report = {
        "expected": {
            "final_eer": EXPECTED_FINAL_EER,
            "final_allpairs_eer": EXPECTED_ALLPAIRS_EER,
            "calibration_threshold": EXPECTED_CALIBRATION_THRESHOLD,
            "final_optimal_threshold": EXPECTED_FINAL_OPTIMAL_THRESHOLD,
            "frozen_final_far": EXPECTED_FROZEN_FINAL_FAR,
            "frozen_final_frr": EXPECTED_FROZEN_FINAL_FRR,
        },
        "splits": split_metrics,
        "diffs": {
            "final_eer_diff": final_diff,
            "final_allpairs_eer_diff": allpairs_diff,
            "calibration_threshold_diff": calibration_threshold_diff,
            "final_optimal_threshold_diff": final_threshold_diff,
            "frozen_final_far_diff": frozen_far_diff,
            "frozen_final_frr_diff": frozen_frr_diff,
        },
        "frozen_threshold_recheck": frozen_rows,
        "smoke_teacher_reconstruction_pass": teacher_reconstruction_pass,
        "threshold_failure_reproduced": threshold_failure_reproduced,
        "final_test_used_for_training": False,
        "notes": [] if teacher_reconstruction_pass else ["actual_diff fields show why exact 1e-6 reconstruction did not pass"],
    }
    write_json(RESULTS_DIR / "teacher_threshold_reconstruction.json", report)
    return report

