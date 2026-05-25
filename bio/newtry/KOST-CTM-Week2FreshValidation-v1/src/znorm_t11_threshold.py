"""Fresh zNorm and T11 threshold utilities."""

from __future__ import annotations

from typing import Any

import numpy as np


def fit_znorm(features: np.ndarray, cohort_indices: list[int]) -> dict[str, Any]:
    cohort = features[np.asarray(cohort_indices, dtype=int)]
    mean = cohort.mean(axis=0)
    std = cohort.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "mean": mean,
        "std": std,
        "cohort_size": int(cohort.shape[0]),
        "cohort_source": "calibration+validation only",
    }


def apply_znorm(features: np.ndarray, manifest: dict[str, Any]) -> np.ndarray:
    return (features - manifest["mean"]) / manifest["std"]


def t11_threshold(dev_scores: list[dict[str, Any]], target_far: float = 0.010) -> dict[str, Any]:
    impostor = np.asarray([float(s["score"]) for s in dev_scores if int(s["label"]) == 0], dtype=np.float64)
    genuine = np.asarray([float(s["score"]) for s in dev_scores if int(s["label"]) == 1], dtype=np.float64)
    if impostor.size == 0:
        raise ValueError("no dev impostor scores for T11 threshold")
    # Larger scores mean more similar. Select the impostor-tail quantile that
    # gives approximately target FAR on calibration+validation only.
    threshold = float(np.quantile(impostor, 1.0 - target_far, method="higher"))
    dev_far = float(np.mean(impostor >= threshold))
    dev_frr = float(np.mean(genuine < threshold)) if genuine.size else None
    return {
        "fresh_T11_threshold": threshold,
        "target_far": target_far,
        "fresh_dev_FAR": dev_far,
        "fresh_dev_FRR": dev_frr,
        "threshold_protocol": "T11_znorm_imp_far_0p010",
        "final_test_used_for_threshold": False,
    }
