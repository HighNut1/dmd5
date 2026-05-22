from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def eer_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, float]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.size == 0 or np.unique(labels).size < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(labels.astype(np.int8), -scores.astype(np.float32))
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(fpr[idx]), float(-thresholds[idx]), float(fpr[idx]), float(fnr[idx])


def far_frr_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    impostor = scores[labels == 0]
    genuine = scores[labels == 1]
    return float(np.mean(impostor <= threshold)), float(np.mean(genuine > threshold))
