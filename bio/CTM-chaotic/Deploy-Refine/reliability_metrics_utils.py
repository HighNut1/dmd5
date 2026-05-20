from __future__ import annotations

import math
from typing import Any

import numpy as np


EPS = 1e-6


def tag_float(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{float(value):.3g}".replace(".", "p").replace("-", "m")


def weights_to_tag(weights: tuple[float, ...]) -> str:
    return "_".join(tag_float(weight) for weight in weights)


def arrays_from_profile(profile_rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = [key for key in profile_rows[0].keys() if key != "bit_index"]
    out = {"bit_index": np.asarray([int(row["bit_index"]) for row in profile_rows], dtype=np.float64)}
    for key in keys:
        out[key] = np.asarray([float(row.get(key, math.nan)) for row in profile_rows], dtype=np.float64)
    return out


def _safe_minmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if abs(vmax - vmin) <= EPS:
        return np.full(arr.shape, 0.5, dtype=np.float64)
    return (arr - vmin) / (vmax - vmin)


def normalize_reliability(values: np.ndarray, method: str = "rank_percentile") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("reliability must be 1-D")
    if method == "rank_percentile":
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(arr.size, dtype=np.float64)
        ranks[order] = np.arange(arr.size, dtype=np.float64)
        if arr.size <= 1:
            return np.full(arr.shape, 0.5, dtype=np.float64)
        return ranks / float(arr.size - 1)
    if method == "minmax":
        return _safe_minmax(arr)
    if method == "zscore_then_rank":
        std = float(np.std(arr))
        if std <= EPS:
            z = np.zeros_like(arr)
        else:
            z = (arr - float(np.mean(arr))) / std
        return normalize_reliability(z, method="rank_percentile")
    raise ValueError(f"unsupported normalize method: {method}")


def confidence_mean(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return arrays["train_confidence_mean"]


def confidence_median(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return arrays["train_confidence_median"]


def genuine_stability(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return arrays["train_genuine_stability"]


def impostor_separation(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return arrays["train_impostor_diff_rate"]


def stable_discriminative(arrays: dict[str, np.ndarray], lambda_flip: float) -> np.ndarray:
    return arrays["train_impostor_diff_rate"] - float(lambda_flip) * arrays["train_genuine_flip_rate"]


def stable_discriminative_ratio(arrays: dict[str, np.ndarray], clipped: bool = False) -> np.ndarray:
    denom = np.maximum(arrays["train_genuine_flip_rate"], 0.01 if clipped else EPS)
    return arrays["train_impostor_diff_rate"] / denom


def balance_aware_stability(arrays: dict[str, np.ndarray], alpha_balance: float) -> np.ndarray:
    stability = normalize_reliability(arrays["train_genuine_stability"], method="rank_percentile")
    balance = normalize_reliability(arrays["train_bit_balance_score"], method="rank_percentile")
    return stability + float(alpha_balance) * balance


def confidence_stability_hybrid(arrays: dict[str, np.ndarray], a: float, b: float) -> np.ndarray:
    conf = normalize_reliability(arrays["train_confidence_mean"], method="rank_percentile")
    stability = normalize_reliability(arrays["train_genuine_stability"], method="rank_percentile")
    return float(a) * conf + float(b) * stability


def confidence_discriminative_hybrid(
    arrays: dict[str, np.ndarray],
    a: float,
    b: float,
    lambda_flip: float,
) -> np.ndarray:
    conf = normalize_reliability(arrays["train_confidence_mean"], method="rank_percentile")
    discr = normalize_reliability(stable_discriminative(arrays, lambda_flip), method="rank_percentile")
    return float(a) * conf + float(b) * discr


def full_hybrid(
    arrays: dict[str, np.ndarray],
    a: float,
    b: float,
    c: float,
    d: float,
) -> np.ndarray:
    conf = normalize_reliability(arrays["train_confidence_mean"], method="rank_percentile")
    stability = normalize_reliability(arrays["train_genuine_stability"], method="rank_percentile")
    impostor = normalize_reliability(arrays["train_impostor_diff_rate"], method="rank_percentile")
    balance = normalize_reliability(arrays["train_bit_balance_score"], method="rank_percentile")
    return float(a) * conf + float(b) * stability + float(c) * impostor + float(d) * balance


def block_train_quality(arrays: dict[str, np.ndarray], block_size: int = 128) -> np.ndarray:
    dim = int(arrays["bit_index"].size)
    base = stable_discriminative(arrays, 1.0)
    out = np.zeros(dim, dtype=np.float64)
    for start in range(0, dim, int(block_size)):
        end = min(start + int(block_size), dim)
        out[start:end] = float(np.mean(base[start:end]))
    return out


def build_reliability_vector(
    arrays: dict[str, np.ndarray],
    *,
    reliability_source: str,
    normalize_method: str = "rank_percentile",
    lambda_flip: float | None = None,
    alpha_balance: float | None = None,
    hybrid_weights: tuple[float, ...] | None = None,
) -> np.ndarray:
    if reliability_source == "R0_confidence_mean":
        raw = confidence_mean(arrays)
    elif reliability_source == "R1_confidence_median":
        raw = confidence_median(arrays)
    elif reliability_source == "R2_genuine_stability":
        raw = genuine_stability(arrays)
    elif reliability_source == "R3_impostor_separation":
        raw = impostor_separation(arrays)
    elif reliability_source == "R4_stable_discriminative":
        raw = stable_discriminative(arrays, float(lambda_flip))
    elif reliability_source == "R5_stable_discriminative_ratio":
        raw = stable_discriminative_ratio(arrays, clipped=False)
    elif reliability_source == "R5_stable_discriminative_ratio_clipped":
        raw = stable_discriminative_ratio(arrays, clipped=True)
    elif reliability_source == "R6_balance_aware_stability":
        raw = balance_aware_stability(arrays, float(alpha_balance))
    elif reliability_source == "R7_confidence_stability_hybrid":
        if hybrid_weights is None or len(hybrid_weights) != 2:
            raise ValueError("R7 requires two hybrid weights")
        raw = confidence_stability_hybrid(arrays, float(hybrid_weights[0]), float(hybrid_weights[1]))
    elif reliability_source == "R8_confidence_discriminative_hybrid":
        if hybrid_weights is None or len(hybrid_weights) != 2:
            raise ValueError("R8 requires two hybrid weights")
        raw = confidence_discriminative_hybrid(arrays, float(hybrid_weights[0]), float(hybrid_weights[1]), float(lambda_flip))
    elif reliability_source == "R9_full_hybrid":
        if hybrid_weights is None or len(hybrid_weights) != 4:
            raise ValueError("R9 requires four hybrid weights")
        raw = full_hybrid(
            arrays,
            float(hybrid_weights[0]),
            float(hybrid_weights[1]),
            float(hybrid_weights[2]),
            float(hybrid_weights[3]),
        )
    elif reliability_source == "R10_block_train_quality":
        raw = block_train_quality(arrays)
    else:
        raise ValueError(f"unsupported reliability source: {reliability_source}")
    return normalize_reliability(raw, method=normalize_method).astype(np.float32, copy=False)
