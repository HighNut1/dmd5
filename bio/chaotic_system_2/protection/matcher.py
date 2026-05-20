from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve


def validate_same_shape(template_a: np.ndarray, template_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    template_a = np.asarray(template_a)
    template_b = np.asarray(template_b)
    if template_a.shape != template_b.shape:
        raise ValueError(f"template shape mismatch: {template_a.shape} vs {template_b.shape}")
    return template_a, template_b


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 1.0
    cosine = float(np.dot(a, b) / denom)
    cosine = max(min(cosine, 1.0), -1.0)
    return float(1.0 - cosine)


def index_collision_distance(template_a: np.ndarray, template_b: np.ndarray) -> float:
    template_a, template_b = validate_same_shape(template_a, template_b)
    return float(1.0 - np.mean(template_a == template_b))


def bucket_hamming_distance(template_a: np.ndarray, template_b: np.ndarray) -> float:
    template_a, template_b = validate_same_shape(template_a, template_b)
    return float(np.mean(template_a != template_b))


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
