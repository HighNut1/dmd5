from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from build_multimask_templates import summarize_distances


def fusion_methods_for_K(K: int) -> list[str]:
    methods = ["mean", "weighted"]
    if int(K) >= 5:
        methods.append("trimmed_mean")
    return methods


def learn_fusion_weights(train_genuine: np.ndarray, train_impostor: np.ndarray) -> np.ndarray:
    g = np.asarray(train_genuine, dtype=np.float32)
    i = np.asarray(train_impostor, dtype=np.float32)
    gaps = np.mean(i, axis=0) - np.mean(g, axis=0)
    gstd = np.std(g, axis=0)
    raw = np.maximum(gaps / (gstd + 1e-6), 1e-6)
    if not np.isfinite(raw).any() or float(np.sum(raw)) <= 0:
        return np.full(g.shape[1], 1.0 / float(g.shape[1]), dtype=np.float32)
    raw = np.nan_to_num(raw, nan=1e-6, posinf=1e-6, neginf=1e-6)
    return (raw / np.sum(raw)).astype(np.float32, copy=False)


def fuse_matrix(distances: np.ndarray, method: str, weights: np.ndarray | None = None) -> np.ndarray:
    d = np.asarray(distances, dtype=np.float32)
    if d.ndim == 1:
        return d
    if method == "mean":
        return np.mean(d, axis=1).astype(np.float32, copy=False)
    if method == "weighted":
        w = np.asarray(weights, dtype=np.float32) if weights is not None else np.full(d.shape[1], 1.0 / d.shape[1], dtype=np.float32)
        w = w / (np.sum(w) + 1e-6)
        return (d @ w).astype(np.float32, copy=False)
    if method == "trimmed_mean":
        if d.shape[1] < 5:
            return np.mean(d, axis=1).astype(np.float32, copy=False)
        sorted_d = np.sort(d, axis=1)
        return np.mean(sorted_d[:, 1:-1], axis=1).astype(np.float32, copy=False)
    raise ValueError(f"unsupported fusion method: {method}")


def evaluate_fusion(
    config_name: str,
    K: int,
    G: int,
    fusion_method: str,
    distance_weighting: str,
    train_genuine_matrix: np.ndarray,
    train_impostor_matrix: np.ndarray,
    test_genuine_matrix: np.ndarray,
    test_impostor_matrix: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    weights = learn_fusion_weights(train_genuine_matrix, train_impostor_matrix) if fusion_method == "weighted" else None
    train_g = fuse_matrix(train_genuine_matrix, fusion_method, weights)
    train_i = fuse_matrix(train_impostor_matrix, fusion_method, weights)
    test_g = fuse_matrix(test_genuine_matrix, fusion_method, weights)
    test_i = fuse_matrix(test_impostor_matrix, fusion_method, weights)
    train_stats = summarize_distances(train_g, train_i)
    test_stats = summarize_distances(test_g, test_i)
    row = {
        "config_name": config_name,
        "fusion_method": fusion_method,
        "distance_weighting": distance_weighting,
        "K": int(K),
        "G": int(G),
        "train_eer": float(train_stats["eer"]),
        "test_eer": float(test_stats["eer"]),
        "test_auc": float(test_stats["auc"]),
        "threshold_at_eer": float(test_stats["threshold_at_eer"]),
        "genuine_mean": float(test_stats["genuine_mean"]),
        "genuine_std": float(test_stats["genuine_std"]),
        "impostor_mean": float(test_stats["impostor_mean"]),
        "impostor_std": float(test_stats["impostor_std"]),
        "gap": float(test_stats["gap"]),
        "fusion_weights": json.dumps([] if weights is None else [float(x) for x in weights.tolist()]),
        "notes": "fusion weights learned on train only" if fusion_method == "weighted" else "no learned test parameter",
    }
    return row, weights if weights is not None else np.full(int(K), 1.0 / float(K), dtype=np.float32), test_g, test_i
