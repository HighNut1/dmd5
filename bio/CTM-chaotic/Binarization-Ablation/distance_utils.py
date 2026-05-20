from __future__ import annotations

import numpy as np


EPS = 1e-6


def _as_float(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def _as_bool(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(bool, copy=False)


def _ensure_probe_matrix(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim == 1:
        return arr[None, :]
    return arr


def _pair_weights(w_a: np.ndarray, w_b: np.ndarray, merge: str = "mean") -> np.ndarray:
    left = _as_float(w_a)
    right = _as_float(_ensure_probe_matrix(w_b))
    if merge == "mean":
        return 0.5 * (right + left[None, :])
    if merge == "min":
        return np.minimum(right, left[None, :])
    if merge == "product":
        return right * left[None, :]
    raise ValueError(f"unsupported weight merge: {merge}")


def hamming_distance(binary_a: np.ndarray, binary_b: np.ndarray) -> np.ndarray:
    a = _as_bool(binary_a)
    b = _as_bool(_ensure_probe_matrix(binary_b))
    return np.mean(b != a[None, :], axis=1).astype(np.float32, copy=False)


def weighted_hamming_distance(
    binary_a: np.ndarray,
    binary_b: np.ndarray,
    conf_a: np.ndarray,
    conf_b: np.ndarray,
    power: float = 2.0,
    merge: str = "min",
) -> np.ndarray:
    a = _as_bool(binary_a)
    b = _as_bool(_ensure_probe_matrix(binary_b))
    wa = np.power(np.clip(np.abs(_as_float(conf_a)), EPS, None), float(power))
    wb = np.power(np.clip(np.abs(_as_float(_ensure_probe_matrix(conf_b))), EPS, None), float(power))
    weights = _pair_weights(wa, wb, merge=merge)
    mismatch = (b != a[None, :]).astype(np.float32, copy=False)
    return (np.sum(mismatch * weights, axis=1) / (np.sum(weights, axis=1) + EPS)).astype(np.float32, copy=False)


def cosine_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    denom = (np.linalg.norm(a) * np.linalg.norm(b, axis=1)) + EPS
    return (1.0 - (b @ a) / denom).astype(np.float32, copy=False)


def l2_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    return np.linalg.norm(b - a[None, :], axis=1).astype(np.float32, copy=False)


def squared_l2_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    diff = b - a[None, :]
    return np.sum(diff * diff, axis=1).astype(np.float32, copy=False)


def l1_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    return np.mean(np.abs(b - a[None, :]), axis=1).astype(np.float32, copy=False)


def negative_dot_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    return (-(b @ a)).astype(np.float32, copy=False)


def weighted_l1_distance(x: np.ndarray, y: np.ndarray, w_a: np.ndarray, w_b: np.ndarray, merge: str = "mean") -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    weights = _pair_weights(np.clip(np.abs(_as_float(w_a)), EPS, None), np.clip(np.abs(_as_float(_ensure_probe_matrix(w_b))), EPS, None), merge=merge)
    diff = np.abs(b - a[None, :])
    return (np.sum(diff * weights, axis=1) / (np.sum(weights, axis=1) + EPS)).astype(np.float32, copy=False)


def weighted_l2_distance(x: np.ndarray, y: np.ndarray, w_a: np.ndarray, w_b: np.ndarray, merge: str = "mean") -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    weights = _pair_weights(np.clip(np.abs(_as_float(w_a)), EPS, None), np.clip(np.abs(_as_float(_ensure_probe_matrix(w_b))), EPS, None), merge=merge)
    diff = b - a[None, :]
    return np.sqrt(np.sum(diff * diff * weights, axis=1) / (np.sum(weights, axis=1) + EPS)).astype(np.float32, copy=False)


def weighted_cosine_distance(x: np.ndarray, y: np.ndarray, w_a: np.ndarray, w_b: np.ndarray, merge: str = "mean") -> np.ndarray:
    a = _as_float(x)
    b = _as_float(_ensure_probe_matrix(y))
    weights = _pair_weights(np.clip(np.abs(_as_float(w_a)), EPS, None), np.clip(np.abs(_as_float(_ensure_probe_matrix(w_b))), EPS, None), merge=merge)
    aw = a[None, :] * weights
    numerator = np.sum(aw * b, axis=1)
    denom = np.sqrt(np.sum(weights * a[None, :] * a[None, :], axis=1)) * np.sqrt(np.sum(weights * b * b, axis=1))
    return (1.0 - numerator / (denom + EPS)).astype(np.float32, copy=False)


def get_distance_fn(name: str):
    table = {
        "hamming": hamming_distance,
        "weighted_hamming": weighted_hamming_distance,
        "cosine": cosine_distance,
        "l2": l2_distance,
        "squared_l2": squared_l2_distance,
        "l1": l1_distance,
        "negative_dot": negative_dot_distance,
        "weighted_l1": weighted_l1_distance,
        "weighted_l2": weighted_l2_distance,
        "weighted_cosine": weighted_cosine_distance,
    }
    try:
        return table[str(name)]
    except KeyError as exc:
        raise ValueError(f"unsupported distance: {name}") from exc
