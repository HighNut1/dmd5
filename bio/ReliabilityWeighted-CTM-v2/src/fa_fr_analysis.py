from __future__ import annotations

import numpy as np


def classify_errors(distances: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int8)
    pred_genuine = np.asarray(distances, dtype=np.float32) <= float(threshold)
    fa = pred_genuine & (labels == 0)
    fr = (~pred_genuine) & (labels == 1)
    return fa, fr, fa | fr


def transition_counts(candidate_errors: np.ndarray, baseline_errors: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels, dtype=np.int8)
    candidate_errors = np.asarray(candidate_errors, dtype=bool)
    baseline_errors = np.asarray(baseline_errors, dtype=bool)
    corrected = baseline_errors & (~candidate_errors)
    new = candidate_errors & (~baseline_errors)
    return {
        "corrected_FA_count": int(np.sum(corrected & (labels == 0))),
        "new_FA_count": int(np.sum(new & (labels == 0))),
        "corrected_FR_count": int(np.sum(corrected & (labels == 1))),
        "new_FR_count": int(np.sum(new & (labels == 1))),
        "net_error_change": int(np.sum(candidate_errors) - np.sum(baseline_errors)),
    }

