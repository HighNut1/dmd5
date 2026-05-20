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
        best = (math.inf, math.nan, math.nan, math.nan, math.nan)
        for threshold in thresholds:
            far = float(np.mean(i <= threshold))
            frr = float(np.mean(g > threshold))
            gap = abs(far - frr)
            if gap < best[0]:
                best = (gap, 0.5 * (far + frr), float(threshold), far, frr)
        return {"eer": best[1], "auc": math.nan, "threshold": best[2], "far": best[3], "frr": best[4]}


def split_scores(rows: list[dict[str, Any]], score_key: str) -> tuple[np.ndarray, np.ndarray]:
    genuine = [float(row[score_key]) for row in rows if str(row["is_genuine"]) == "1"]
    impostor = [float(row[score_key]) for row in rows if str(row["is_genuine"]) == "0"]
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def summarize_by_threshold(rows: list[dict[str, Any]], score_key: str, threshold: float) -> dict[str, float | int]:
    g, i = split_scores(rows, score_key)
    if g.size == 0 or i.size == 0:
        return {
            "operating_error": math.nan,
            "far": math.nan,
            "frr": math.nan,
            "FA_count": 0,
            "FR_count": 0,
            "num_genuine": int(g.size),
            "num_impostor": int(i.size),
        }
    fa = i <= float(threshold)
    fr = g > float(threshold)
    return {
        "operating_error": float(0.5 * (np.mean(fa) + np.mean(fr))),
        "far": float(np.mean(fa)),
        "frr": float(np.mean(fr)),
        "FA_count": int(np.sum(fa)),
        "FR_count": int(np.sum(fr)),
        "num_genuine": int(g.size),
        "num_impostor": int(i.size),
    }


def summarize_oracle(rows: list[dict[str, Any]], score_key: str) -> dict[str, float | int]:
    g, i = split_scores(rows, score_key)
    roc = roc_eer_auc(g, i)
    return {
        "oracle_eer": float(roc["eer"]),
        "oracle_auc": float(roc["auc"]),
        "oracle_threshold": float(roc["threshold"]),
        "genuine_mean": float(np.mean(g)) if g.size else math.nan,
        "impostor_mean": float(np.mean(i)) if i.size else math.nan,
        "gap": float(np.mean(i) - np.mean(g)) if g.size and i.size else math.nan,
    }


def threshold_at_eer(rows: list[dict[str, Any]], score_key: str) -> float:
    g, i = split_scores(rows, score_key)
    return float(roc_eer_auc(g, i)["threshold"])


def rank01(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[order] = np.arange(arr.size, dtype=np.float64)
    return (ranks / float(arr.size - 1)).astype(np.float32)


def finite_float(value: Any, default: float = math.nan) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default

