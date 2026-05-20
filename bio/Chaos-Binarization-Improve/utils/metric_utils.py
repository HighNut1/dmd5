from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from sklearn.metrics import auc, roc_curve
except Exception:  # pragma: no cover - fallback only
    auc = None
    roc_curve = None


def summarize_array(values: np.ndarray) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
            "median": math.nan,
            "num": 0,
        }
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "num": int(arr.size),
    }


def percentile_summary(values: np.ndarray, percentiles: list[int | float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {f"p{int(p)}": math.nan for p in percentiles}
    return {f"p{int(p)}": float(np.percentile(arr, p)) for p in percentiles}


def binary_entropy(bit_mean: np.ndarray, log_base: int = 2) -> np.ndarray:
    probs = np.clip(np.asarray(bit_mean, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    entropy = -(probs * np.log(probs) + (1.0 - probs) * np.log(1.0 - probs))
    if int(log_base) == 2:
        entropy = entropy / math.log(2.0)
    return entropy.astype(np.float64, copy=False)


def compute_roc_eer_threshold(
    positive_distances: np.ndarray,
    negative_distances: np.ndarray,
) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}

    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32)

    if roc_curve is not None and auc is not None:
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        return {
            "eer": float(fpr[idx]),
            "auc": float(auc(fpr, tpr)),
            "eer_threshold": float(-thresholds[idx]),
        }

    thresholds = np.unique(np.concatenate([positive, negative]))
    if thresholds.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}
    best = None
    for threshold in thresholds:
        fpr = float(np.mean(negative <= threshold))
        fnr = float(np.mean(positive > threshold))
        gap = abs(fpr - fnr)
        if best is None or gap < best[0]:
            best = (gap, fpr, threshold)
    return {
        "eer": math.nan if best is None else float(best[1]),
        "auc": math.nan,
        "eer_threshold": math.nan if best is None else float(best[2]),
    }


def rank_desc(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    out = np.empty(arr.shape[0], dtype=np.int64)
    out[order] = np.arange(1, arr.shape[0] + 1, dtype=np.int64)
    return out


def rank_asc(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    out = np.empty(arr.shape[0], dtype=np.int64)
    out[order] = np.arange(1, arr.shape[0] + 1, dtype=np.int64)
    return out


def summarize_distance_set(positive: np.ndarray, negative: np.ndarray, negative_name: str = "impostor") -> dict[str, Any]:
    return {
        "positive": summarize_array(positive),
        negative_name: summarize_array(negative),
        **compute_roc_eer_threshold(positive, negative),
        "margin": float(np.mean(negative) - np.mean(positive)) if len(positive) and len(negative) else math.nan,
    }

