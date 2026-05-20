from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve


def _extract_template_and_weights(obj: Any) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(obj, Mapping):
        template = np.asarray(obj["template"])
        weights = None
        if obj.get("weights") is not None:
            weights = np.asarray(obj["weights"], dtype=np.float32)
        return template, weights
    return np.asarray(obj), None


def _resolve_weights(
    template_a: np.ndarray,
    template_b: np.ndarray,
    weights: np.ndarray | None,
    weights_a: np.ndarray | None,
    weights_b: np.ndarray | None,
) -> np.ndarray | None:
    if weights is not None:
        resolved = np.asarray(weights, dtype=np.float32)
    elif weights_a is not None and weights_b is not None:
        resolved = 0.5 * (weights_a + weights_b)
    else:
        resolved = weights_a if weights_a is not None else weights_b

    if resolved is None:
        return None

    resolved = np.asarray(resolved, dtype=np.float32)
    if resolved.shape != template_a.shape:
        raise ValueError(f"weight shape mismatch: {resolved.shape} vs {template_a.shape}")
    return resolved


def validate_same_shape(template_a: Any, template_b: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    array_a, weights_a = _extract_template_and_weights(template_a)
    array_b, weights_b = _extract_template_and_weights(template_b)
    if array_a.shape != array_b.shape:
        raise ValueError(f"template shape mismatch: {array_a.shape} vs {array_b.shape}")
    return array_a, array_b, _resolve_weights(array_a, array_b, None, weights_a, weights_b)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 1.0
    cosine = float(np.dot(a, b) / denom)
    cosine = max(min(cosine, 1.0), -1.0)
    return float(1.0 - cosine)


def index_collision_distance(template_a: Any, template_b: Any) -> float:
    array_a, array_b, _ = validate_same_shape(template_a, template_b)
    return float(1.0 - np.mean(array_a == array_b))


def weighted_index_collision_distance(template_a: Any, template_b: Any, weights: np.ndarray | None = None) -> float:
    array_a, array_b, inferred = validate_same_shape(template_a, template_b)
    resolved = _resolve_weights(array_a, array_b, weights, inferred, None)
    if resolved is None:
        return index_collision_distance(array_a, array_b)
    mismatch = (array_a != array_b).astype(np.float32)
    return float(np.sum(resolved * mismatch) / (np.sum(resolved) + 1e-12))


def bucket_hamming_distance(template_a: Any, template_b: Any) -> float:
    array_a, array_b, _ = validate_same_shape(template_a, template_b)
    return float(np.mean(array_a != array_b))


def weighted_hamming_distance(template_a: Any, template_b: Any, weights: np.ndarray | None = None) -> float:
    array_a, array_b, inferred = validate_same_shape(template_a, template_b)
    resolved = _resolve_weights(array_a, array_b, weights, inferred, None)
    if resolved is None:
        return bucket_hamming_distance(array_a, array_b)
    mismatch = (array_a != array_b).astype(np.float32)
    return float(np.sum(resolved * mismatch) / (np.sum(resolved) + 1e-12))


def ternary_mismatch_distance(
    template_a: Any,
    template_b: Any,
    weights: np.ndarray | None = None,
    ignore_zero: bool = True,
) -> float:
    array_a, array_b, inferred = validate_same_shape(template_a, template_b)
    resolved = _resolve_weights(array_a, array_b, weights, inferred, None)
    if ignore_zero:
        valid = (array_a != 0) & (array_b != 0)
        if not np.any(valid):
            return 1.0
        mismatch = (array_a != array_b).astype(np.float32) * valid.astype(np.float32)
        if resolved is None:
            return float(np.sum(mismatch) / np.sum(valid))
        return float(np.sum(resolved * mismatch) / (np.sum(resolved * valid.astype(np.float32)) + 1e-12))

    mismatch = (array_a != array_b).astype(np.float32)
    if resolved is None:
        return float(np.mean(mismatch))
    return float(np.sum(resolved * mismatch) / (np.sum(resolved) + 1e-12))


def summarize_values(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float32)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
        "num": int(len(values)),
    }


def compute_roc_eer_threshold(genuine_distances: np.ndarray, impostor_distances: np.ndarray) -> dict[str, Any]:
    genuine_distances = np.asarray(genuine_distances, dtype=np.float32)
    impostor_distances = np.asarray(impostor_distances, dtype=np.float32)

    y_true = np.concatenate(
        [
            np.ones(len(genuine_distances), dtype=np.int32),
            np.zeros(len(impostor_distances), dtype=np.int32),
        ]
    )
    y_score = -np.concatenate([genuine_distances, impostor_distances]).astype(np.float32)

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    eer_index = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        "eer": float(fpr[eer_index]),
        "auc": float(auc(fpr, tpr)),
        "eer_threshold": float(-thresholds[eer_index]),
    }


def evaluate_distance_distributions(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, Any]:
    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)
    roc_info = compute_roc_eer_threshold(genuine, impostor)
    return {
        "genuine": summarize_values(genuine),
        "impostor": summarize_values(impostor),
        "eer": float(roc_info["eer"]),
        "auc": float(roc_info["auc"]),
        "eer_threshold": float(roc_info["eer_threshold"]),
        "margin": float(np.mean(impostor) - np.mean(genuine)),
    }
