from __future__ import annotations

from typing import Any

import numpy as np

from chaos_sequence_utils import chaos_sequence, stable_hash_to_float_seed


EPS = 1e-6


def normalize_score(x: np.ndarray, method: str = "minmax") -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    if method == "minmax":
        lo = float(np.min(values))
        hi = float(np.max(values))
        if hi - lo < EPS:
            return np.full_like(values, 0.5, dtype=np.float32)
        return ((values - lo) / (hi - lo)).astype(np.float32, copy=False)
    if method == "zsigmoid":
        mean = float(np.mean(values))
        std = float(np.std(values))
        if std < EPS:
            return np.full_like(values, 0.5, dtype=np.float32)
        z = np.clip((values - mean) / std, -20.0, 20.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32, copy=False)
    raise ValueError(f"unsupported normalize method: {method}")


def compute_global_bit_reliability(
    embeddings: np.ndarray,
    labels: np.ndarray | None = None,
    paths: np.ndarray | None = None,
    mode: str = "confidence_mean",
    alpha_var: float = 0.1,
) -> np.ndarray:
    del paths
    embeddings = np.asarray(embeddings, dtype=np.float32)
    abs_embeddings = np.abs(embeddings)
    mode = str(mode)

    if mode == "confidence_mean":
        return normalize_score(np.mean(abs_embeddings, axis=0))
    if mode == "confidence_median":
        return normalize_score(np.median(abs_embeddings, axis=0))
    if mode == "bit_variance":
        binary = (embeddings >= 0.0).astype(np.float32, copy=False)
        p = np.mean(binary, axis=0)
        return normalize_score(4.0 * p * (1.0 - p))
    if mode == "hybrid_conf_var":
        binary = (embeddings >= 0.0).astype(np.float32, copy=False)
        p = np.mean(binary, axis=0)
        conf = normalize_score(np.mean(abs_embeddings, axis=0))
        var = normalize_score(4.0 * p * (1.0 - p))
        return normalize_score(conf + float(alpha_var) * var)
    if mode == "genuine_stability":
        if labels is None:
            raise ValueError("labels are required for genuine_stability")
        labels_arr = np.asarray(labels)
        binary = (embeddings >= 0.0).astype(np.uint8, copy=False)
        flip_sum = np.zeros(binary.shape[1], dtype=np.float64)
        flip_count = 0
        for label in np.unique(labels_arr):
            indices = np.flatnonzero(labels_arr == label)
            if indices.size < 2:
                continue
            ref = binary[indices[0]]
            flips = binary[indices[1:]] != ref[None, :]
            flip_sum += np.sum(flips, axis=0)
            flip_count += int(flips.shape[0])
        if flip_count == 0:
            return np.full(binary.shape[1], 0.5, dtype=np.float32)
        return normalize_score(1.0 - flip_sum / float(flip_count))

    raise ValueError(f"unsupported reliability mode: {mode}")


def _rank_desc(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def confidence_chaos_scores(
    user_id: str,
    ctm_seed: str,
    dim: int,
    reliability: np.ndarray,
    map_type: str,
    params: dict[str, Any] | None,
    eta: float,
    combine_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    dim = int(dim)
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[:dim]
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params or {}))
    chaos = chaos_sequence(seed, dim, str(map_type), dict(params or {})).astype(np.float32, copy=False)
    eta = float(eta)
    combine_mode = str(combine_mode)

    if combine_mode == "additive":
        score = rel + eta * (chaos - 0.5)
    elif combine_mode == "convex":
        score = (1.0 - eta) * rel + eta * chaos
    elif combine_mode == "rank_fusion":
        rank_reliability = _rank_desc(rel)
        rank_chaos = _rank_desc(chaos)
        score = -rank_reliability - eta * rank_chaos
    else:
        raise ValueError(f"unsupported combine_mode: {combine_mode}")

    return score.astype(np.float32, copy=False), chaos


def select_confidence_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    G: int,
    reliability: np.ndarray,
    map_type: str,
    params: dict[str, Any] | None = None,
    eta: float = 0.1,
    combine_mode: str = "convex",
) -> np.ndarray:
    dim = int(dim)
    G = int(G)
    if G <= 0:
        raise ValueError("G must be positive")
    if G > dim:
        raise ValueError(f"G={G} cannot exceed dim={dim}")
    score, _ = confidence_chaos_scores(
        user_id=user_id,
        ctm_seed=ctm_seed,
        dim=dim,
        reliability=reliability,
        map_type=map_type,
        params=dict(params or {}),
        eta=float(eta),
        combine_mode=combine_mode,
    )
    return np.argsort(-score, kind="mergesort")[:G].astype(np.int64, copy=False)


def select_confidence_only_bits(reliability: np.ndarray, G: int) -> np.ndarray:
    G = int(G)
    score = normalize_score(np.asarray(reliability, dtype=np.float32))
    if G <= 0:
        raise ValueError("G must be positive")
    if G > score.size:
        raise ValueError(f"G={G} cannot exceed dim={score.size}")
    return np.argsort(-score, kind="mergesort")[:G].astype(np.int64, copy=False)
