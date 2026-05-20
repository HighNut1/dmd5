from __future__ import annotations

from typing import Any

import numpy as np

from chaos_sequence_utils import chaos_sequence, stable_hash_to_float_seed, stable_hash_to_uint64
from confidence_selector_utils import normalize_score


EPS = 1e-12
RANK_MODE_CURRENT = "current"
RANK_MODE_AVERAGE_TIE = "average_tie"
RANK_MODE_HASH_TIE = "hash_tie"
RANK_MODE_RANDOM_TIE = "random_tie"
RANK_MODE_REVERSE_INDEX_TIE = "reverse_index_tie"
RANK_MODE_PURE_CHAOS_WHEN_CONSTANT = "pure_chaos_when_constant"


def rank_mode_to_tie_mode(rank_mode: str) -> str:
    rank_mode = str(rank_mode)
    mapping = {
        RANK_MODE_CURRENT: "bit_index",
        RANK_MODE_AVERAGE_TIE: "average_rank",
        RANK_MODE_HASH_TIE: "hash",
        RANK_MODE_RANDOM_TIE: "random",
        RANK_MODE_REVERSE_INDEX_TIE: "reverse_index",
        RANK_MODE_PURE_CHAOS_WHEN_CONSTANT: "pure_chaos_when_constant",
    }
    return mapping.get(rank_mode, rank_mode)


def is_constant_reliability(values: np.ndarray, atol: float = 1e-12) -> bool:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return True
    return bool(np.max(arr) - np.min(arr) <= float(atol))


def _rank_desc_current(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def _average_rank_desc(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and abs(float(sorted_arr[end]) - float(sorted_arr[start])) <= EPS:
            end += 1
        avg_rank = 0.5 * float(start + end - 1)
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def _tie_sorted_indices(
    indices: np.ndarray,
    rank_mode: str,
    user_id: str,
    ctm_seed: str,
    tie_seed: int,
    seed_prefix: str,
) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size <= 1:
        return idx

    if rank_mode == RANK_MODE_CURRENT:
        return np.sort(idx, kind="mergesort")
    if rank_mode == RANK_MODE_REVERSE_INDEX_TIE:
        return np.sort(idx, kind="mergesort")[::-1]
    if rank_mode == RANK_MODE_HASH_TIE:
        keys = np.asarray(
            [
                stable_hash_to_uint64(
                    "hash_tie",
                    str(seed_prefix),
                    str(ctm_seed),
                    str(user_id),
                    int(bit_id),
                    int(tie_seed),
                )
                for bit_id in idx
            ],
            dtype=np.uint64,
        )
        order = np.argsort(keys, kind="mergesort")
        return idx[order]
    if rank_mode == RANK_MODE_RANDOM_TIE:
        base = np.sort(idx, kind="mergesort")
        rng = np.random.default_rng(
            stable_hash_to_uint64(
                "random_tie",
                str(seed_prefix),
                str(ctm_seed),
                str(user_id),
                int(tie_seed),
                int(base.size),
            )
        )
        return base[rng.permutation(base.size)]
    raise ValueError(f"unsupported tie rank mode: {rank_mode}")


def _rank_desc_with_tie_policy(
    values: np.ndarray,
    rank_mode: str,
    user_id: str,
    ctm_seed: str,
    tie_seed: int = 0,
    seed_prefix: str = "",
) -> np.ndarray:
    if rank_mode == RANK_MODE_AVERAGE_TIE:
        return _average_rank_desc(values)

    if rank_mode not in {
        RANK_MODE_CURRENT,
        RANK_MODE_HASH_TIE,
        RANK_MODE_RANDOM_TIE,
        RANK_MODE_REVERSE_INDEX_TIE,
    }:
        raise ValueError(f"unsupported rank mode for tie-policy ranking: {rank_mode}")

    arr = np.asarray(values, dtype=np.float64)
    global_order = np.argsort(-arr, kind="mergesort")
    sorted_arr = arr[global_order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and abs(float(sorted_arr[end]) - float(sorted_arr[start])) <= EPS:
            end += 1
        group = global_order[start:end]
        ordered_group = _tie_sorted_indices(
            group,
            rank_mode=rank_mode,
            user_id=user_id,
            ctm_seed=ctm_seed,
            tie_seed=int(tie_seed),
            seed_prefix=seed_prefix,
        )
        ranks[ordered_group] = np.arange(start, end, dtype=np.float64)
        start = end
    return ranks


def _pure_chaos_rank(chaos: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(chaos, dtype=np.float64), kind="mergesort")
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
    rank_mode: str = RANK_MODE_CURRENT,
    tie_seed: int = 0,
    seed_prefix: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    dim = int(dim)
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[:dim]
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params or {}))
    chaos = chaos_sequence(seed, dim, str(map_type), dict(params or {})).astype(np.float32, copy=False)
    eta = float(eta)
    combine_mode = str(combine_mode)
    rank_mode = str(rank_mode)

    if combine_mode == "additive":
        score = rel + eta * (chaos - 0.5)
    elif combine_mode == "convex":
        score = (1.0 - eta) * rel + eta * chaos
    elif combine_mode == "rank_fusion":
        if rank_mode == RANK_MODE_PURE_CHAOS_WHEN_CONSTANT and is_constant_reliability(rel):
            pure_chaos_rank = _pure_chaos_rank(chaos)
            score = -pure_chaos_rank
        else:
            rel_rank_mode = rank_mode if rank_mode != RANK_MODE_PURE_CHAOS_WHEN_CONSTANT else RANK_MODE_CURRENT
            rank_reliability = _rank_desc_with_tie_policy(
                rel,
                rank_mode=rel_rank_mode,
                user_id=user_id,
                ctm_seed=ctm_seed,
                tie_seed=int(tie_seed),
                seed_prefix=seed_prefix,
            )
            rank_chaos = _rank_desc_current(chaos)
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
    rank_mode: str = RANK_MODE_CURRENT,
    tie_seed: int = 0,
    seed_prefix: str = "",
) -> np.ndarray:
    dim = int(dim)
    G = int(G)
    if G <= 0:
        raise ValueError("G must be positive")
    if G > dim:
        raise ValueError(f"G={G} cannot exceed dim={dim}")

    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[:dim]
    if combine_mode == "rank_fusion" and str(rank_mode) == RANK_MODE_PURE_CHAOS_WHEN_CONSTANT and is_constant_reliability(rel):
        seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params or {}))
        chaos = chaos_sequence(seed, dim, str(map_type), dict(params or {})).astype(np.float32, copy=False)
        return np.argsort(chaos, kind="mergesort")[:G].astype(np.int64, copy=False)

    score, _ = confidence_chaos_scores(
        user_id=user_id,
        ctm_seed=ctm_seed,
        dim=dim,
        reliability=reliability,
        map_type=map_type,
        params=dict(params or {}),
        eta=float(eta),
        combine_mode=combine_mode,
        rank_mode=rank_mode,
        tie_seed=int(tie_seed),
        seed_prefix=seed_prefix,
    )
    return np.argsort(-score, kind="mergesort")[:G].astype(np.int64, copy=False)
