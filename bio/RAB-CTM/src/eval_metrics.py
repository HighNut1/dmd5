from __future__ import annotations

import math
from typing import Any

import numpy as np


EPS = 1e-6


def roc_eer_auc(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float]:
    g = np.asarray(genuine, dtype=np.float32)
    i = np.asarray(impostor, dtype=np.float32)
    if g.size == 0 or i.size == 0:
        return {"eer": math.nan, "auc": math.nan, "threshold": math.nan, "far": math.nan, "frr": math.nan}
    y_true = np.concatenate([np.ones(g.size, dtype=np.int8), np.zeros(i.size, dtype=np.int8)])
    scores = -np.concatenate([g, i]).astype(np.float32)
    try:
        from sklearn.metrics import auc, roc_curve

        fpr, tpr, thresholds = roc_curve(y_true, scores)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        return {
            "eer": float(0.5 * (fpr[idx] + fnr[idx])),
            "auc": float(auc(fpr, tpr)),
            "threshold": float(-thresholds[idx]),
            "far": float(fpr[idx]),
            "frr": float(fnr[idx]),
        }
    except Exception:
        thresholds = np.unique(np.concatenate([g, i]))
        best = (math.inf, math.nan, math.nan, math.nan)
        for thr in thresholds:
            far = float(np.mean(i <= thr))
            frr = float(np.mean(g > thr))
            gap = abs(far - frr)
            if gap < best[0]:
                best = (gap, 0.5 * (far + frr), far, frr)
                best_thr = float(thr)
        return {"eer": float(best[1]), "auc": math.nan, "threshold": best_thr, "far": float(best[2]), "frr": float(best[3])}


def summarize_scores(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float | int]:
    g = np.asarray(genuine, dtype=np.float32)
    i = np.asarray(impostor, dtype=np.float32)
    roc = roc_eer_auc(g, i)
    return {
        "eer": float(roc["eer"]),
        "auc": float(roc["auc"]),
        "threshold": float(roc["threshold"]),
        "far_at_eer": float(roc["far"]),
        "frr_at_eer": float(roc["frr"]),
        "genuine_mean": float(np.mean(g)) if g.size else math.nan,
        "genuine_std": float(np.std(g)) if g.size else math.nan,
        "impostor_mean": float(np.mean(i)) if i.size else math.nan,
        "impostor_std": float(np.std(i)) if i.size else math.nan,
        "gap": float(np.mean(i) - np.mean(g)) if g.size and i.size else math.nan,
        "num_genuine": int(g.size),
        "num_impostor": int(i.size),
    }


def threshold_errors(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(genuine, dtype=np.float32)
    i = np.asarray(impostor, dtype=np.float32)
    fr = g > float(threshold)
    fa = i <= float(threshold)
    return fr, fa


def error_change(
    base_g: np.ndarray,
    base_i: np.ndarray,
    cand_g: np.ndarray,
    cand_i: np.ndarray,
    base_thr: float,
    cand_thr: float,
) -> dict[str, int]:
    base_fr, base_fa = threshold_errors(base_g, base_i, base_thr)
    cand_fr, cand_fa = threshold_errors(cand_g, cand_i, cand_thr)
    return {
        "FA_count": int(np.sum(cand_fa)),
        "FR_count": int(np.sum(cand_fr)),
        "base_FA_count": int(np.sum(base_fa)),
        "base_FR_count": int(np.sum(base_fr)),
        "corrected_FA_count": int(np.sum(base_fa & ~cand_fa)),
        "corrected_FR_count": int(np.sum(base_fr & ~cand_fr)),
        "new_FA_count": int(np.sum(~base_fa & cand_fa)),
        "new_FR_count": int(np.sum(~base_fr & cand_fr)),
    }


def normalized_hamming_for_pairs(
    hard_pm1: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    indices: np.ndarray | list[int] | None = None,
    weights: np.ndarray | None = None,
    chunk_size: int = 8192,
) -> np.ndarray:
    hard = np.asarray(hard_pm1)
    idx = np.arange(hard.shape[1], dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    out = np.empty(left.size, dtype=np.float32)
    if weights is None:
        w = None
        denom = float(max(1, idx.size))
    else:
        w = np.asarray(weights, dtype=np.float32)
        w = np.clip(np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0), EPS, None)
        denom = float(np.sum(w) + EPS)
    for start in range(0, left.size, chunk_size):
        end = min(start + chunk_size, left.size)
        mismatch = (hard[left[start:end]][:, idx] != hard[right[start:end]][:, idx]).astype(np.float32, copy=False)
        out[start:end] = mismatch.mean(axis=1) if w is None else (mismatch @ w) / denom
    return out


def confidence_hamming_for_pairs(
    hard_pm1: np.ndarray,
    z: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    indices: np.ndarray | list[int],
    confidence_power: float = 2.0,
    chunk_size: int = 8192,
) -> np.ndarray:
    hard = np.asarray(hard_pm1)
    z = np.asarray(z, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.int64)
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    out = np.empty(left.size, dtype=np.float32)
    for start in range(0, left.size, chunk_size):
        end = min(start + chunk_size, left.size)
        a = hard[left[start:end]][:, idx]
        b = hard[right[start:end]][:, idx]
        conf_a = np.abs(z[left[start:end]][:, idx]).astype(np.float32, copy=False)
        conf_b = np.abs(z[right[start:end]][:, idx]).astype(np.float32, copy=False)
        weights = np.minimum(conf_a, conf_b)
        if confidence_power != 1.0:
            weights = np.power(np.clip(weights, EPS, None), confidence_power).astype(np.float32, copy=False)
        mismatch = (a != b).astype(np.float32, copy=False)
        out[start:end] = np.sum(mismatch * weights, axis=1) / np.sum(weights, axis=1).clip(min=EPS)
    return out


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[order] = np.arange(arr.size, dtype=np.float64)
    return (ranks / float(arr.size - 1)).astype(np.float32)


def minmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.full(arr.shape, 0.5, dtype=np.float32)
    lo = float(np.nanmin(arr[finite]))
    hi = float(np.nanmax(arr[finite]))
    if hi - lo < EPS:
        out = np.full(arr.shape, 0.5, dtype=np.float32)
        out[~finite] = np.nan
        return out
    out = (arr - lo) / (hi - lo)
    out[~finite] = np.nan
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def mean_finite(values: Any, default: float = math.nan) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    return float(np.mean(arr[finite])) if finite.any() else default

