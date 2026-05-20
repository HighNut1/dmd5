from __future__ import annotations

from typing import Any

import numpy as np

from chaos_sequence_utils import chaos_sequence, stable_hash_to_float_seed, stable_hash_to_uint64
from confidence_selector_utils import normalize_score


EPS = 1e-12

FIX_MODE_CURRENT = "current"
FIX_MODE_PURE_CHAOS_WHEN_CONSTANT = "pure_chaos_when_constant"
FIX_MODE_AVERAGE_TIE = "average_tie"
FIX_MODE_HASH_TIE = "hash_tie"
FIX_MODE_STABLE_FIXED_RANK = "stable_fixed_rank"
LEGACY_MODE_RANDOM_TIE = "random_tie"
LEGACY_MODE_REVERSE_INDEX_TIE = "reverse_index_tie"

# Compatibility aliases so the runner can reuse the older naming style where helpful.
RANK_MODE_CURRENT = FIX_MODE_CURRENT
RANK_MODE_PURE_CHAOS_WHEN_CONSTANT = FIX_MODE_PURE_CHAOS_WHEN_CONSTANT
RANK_MODE_AVERAGE_TIE = FIX_MODE_AVERAGE_TIE
RANK_MODE_HASH_TIE = FIX_MODE_HASH_TIE
RANK_MODE_STABLE_FIXED_RANK = FIX_MODE_STABLE_FIXED_RANK
RANK_MODE_RANDOM_TIE = LEGACY_MODE_RANDOM_TIE
RANK_MODE_REVERSE_INDEX_TIE = LEGACY_MODE_REVERSE_INDEX_TIE


def resolve_fix_mode(*, fix_mode: str | None = None, rank_mode: str | None = None) -> str:
    mode = str(fix_mode or rank_mode or FIX_MODE_CURRENT)
    if mode not in {
        FIX_MODE_CURRENT,
        FIX_MODE_PURE_CHAOS_WHEN_CONSTANT,
        FIX_MODE_AVERAGE_TIE,
        FIX_MODE_HASH_TIE,
        FIX_MODE_STABLE_FIXED_RANK,
    }:
        raise ValueError(f"unsupported fix_mode/rank_mode: {mode}")
    return mode


def fix_mode_to_tie_mode(fix_mode: str) -> str:
    mode = resolve_fix_mode(fix_mode=fix_mode)
    mapping = {
        FIX_MODE_CURRENT: "bit_index",
        FIX_MODE_PURE_CHAOS_WHEN_CONSTANT: "pure_chaos_when_constant_else_average_rank",
        FIX_MODE_AVERAGE_TIE: "average_rank",
        FIX_MODE_HASH_TIE: "deterministic_hash",
        FIX_MODE_STABLE_FIXED_RANK: "pure_chaos_when_constant_else_average_rank",
    }
    return mapping[mode]


def rank_mode_to_tie_mode(rank_mode: str) -> str:
    return fix_mode_to_tie_mode(rank_mode)


def is_constant_reliability(values: np.ndarray, atol: float = EPS) -> bool:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return True
    return bool(float(np.max(arr)) - float(np.min(arr)) <= float(atol))


def count_reliability_ties(values: np.ndarray, atol: float = EPS) -> int:
    arr = np.sort(np.asarray(values, dtype=np.float64), kind="mergesort")
    if arr.size <= 1:
        return 0
    unique_count = 1
    for idx in range(1, arr.size):
        if abs(float(arr[idx]) - float(arr[idx - 1])) > float(atol):
            unique_count += 1
    return int(arr.size - unique_count)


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


def _tie_sorted_indices_hash(
    indices: np.ndarray,
    *,
    user_id: str,
    ctm_seed: str,
    tie_seed: int,
    seed_prefix: str,
) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size <= 1:
        return idx
    keys = np.asarray(
        [
            stable_hash_to_uint64(
                "fixed_hash_tie",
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


def _rank_desc_hash_tie(
    values: np.ndarray,
    *,
    user_id: str,
    ctm_seed: str,
    tie_seed: int,
    seed_prefix: str,
) -> np.ndarray:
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
        ordered_group = _tie_sorted_indices_hash(
            group,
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


def fixed_rankfusion_diagnostics(
    reliability: np.ndarray,
    *,
    fix_mode: str | None = None,
    rank_mode: str | None = None,
    eps: float = EPS,
) -> dict[str, Any]:
    mode = resolve_fix_mode(fix_mode=fix_mode, rank_mode=rank_mode)
    rel = np.asarray(reliability, dtype=np.float64)
    constant = is_constant_reliability(rel, atol=float(eps))
    num_ties = count_reliability_ties(rel, atol=float(eps))
    fallback = bool(constant and mode in {FIX_MODE_PURE_CHAOS_WHEN_CONSTANT, FIX_MODE_STABLE_FIXED_RANK})

    if mode == FIX_MODE_CURRENT:
        tie_method = "bit_index_stable_argsort"
        uses_bit_index = True
    elif fallback:
        tie_method = "pure_chaos_fallback"
        uses_bit_index = False
    elif mode == FIX_MODE_AVERAGE_TIE:
        tie_method = "average_rank"
        uses_bit_index = False
    elif mode == FIX_MODE_HASH_TIE:
        tie_method = "deterministic_hash"
        uses_bit_index = False
    else:
        tie_method = "average_rank" if num_ties > 0 else "strict_rank_no_ties"
        uses_bit_index = False

    return {
        "fix_mode": mode,
        "constant_fallback_triggered": fallback,
        "num_reliability_ties": int(num_ties),
        "tie_handling_method": tie_method,
        "uses_bit_index_tie_break": bool(uses_bit_index),
        "hidden_index_bias_allowed": bool(mode == FIX_MODE_CURRENT),
        "is_constant_reliability": bool(constant),
    }


def _reliability_rank(
    reliability: np.ndarray,
    *,
    chaos: np.ndarray,
    user_id: str,
    ctm_seed: str,
    fix_mode: str,
    tie_seed: int,
    seed_prefix: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    diagnostics = fixed_rankfusion_diagnostics(reliability, fix_mode=fix_mode)
    if diagnostics["constant_fallback_triggered"]:
        return None, diagnostics

    if fix_mode == FIX_MODE_CURRENT:
        return _rank_desc_current(reliability), diagnostics
    if fix_mode == FIX_MODE_AVERAGE_TIE:
        return _average_rank_desc(reliability), diagnostics
    if fix_mode == FIX_MODE_HASH_TIE:
        return _rank_desc_hash_tie(
            reliability,
            user_id=user_id,
            ctm_seed=ctm_seed,
            tie_seed=int(tie_seed),
            seed_prefix=seed_prefix,
        ), diagnostics
    if fix_mode in {FIX_MODE_PURE_CHAOS_WHEN_CONSTANT, FIX_MODE_STABLE_FIXED_RANK}:
        # Both modes share the neutral non-constant behavior:
        # ties use average rank and never fall back to bit index order.
        return _average_rank_desc(reliability), diagnostics
    raise ValueError(f"unsupported fix_mode: {fix_mode}")


def confidence_chaos_scores(
    user_id: str,
    ctm_seed: str,
    dim: int,
    reliability: np.ndarray,
    map_type: str,
    params: dict[str, Any] | None,
    eta: float,
    combine_mode: str,
    rank_mode: str | None = None,
    fix_mode: str | None = None,
    tie_seed: int = 0,
    seed_prefix: str = "",
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    dim = int(dim)
    mode = resolve_fix_mode(fix_mode=fix_mode, rank_mode=rank_mode)
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[:dim]
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params or {}))
    chaos = chaos_sequence(seed, dim, str(map_type), dict(params or {})).astype(np.float32, copy=False)
    eta = float(eta)
    combine_mode = str(combine_mode)

    diagnostics = fixed_rankfusion_diagnostics(rel, fix_mode=mode)

    if combine_mode == "additive":
        score = rel + eta * (chaos - 0.5)
    elif combine_mode == "convex":
        score = (1.0 - eta) * rel + eta * chaos
    elif combine_mode == "rank_fusion":
        rank_reliability, diagnostics = _reliability_rank(
            rel,
            chaos=chaos,
            user_id=user_id,
            ctm_seed=ctm_seed,
            fix_mode=mode,
            tie_seed=int(tie_seed),
            seed_prefix=seed_prefix,
        )
        if rank_reliability is None:
            score = -_pure_chaos_rank(chaos)
        else:
            rank_chaos = _rank_desc_current(chaos)
            score = -rank_reliability - eta * rank_chaos
    else:
        raise ValueError(f"unsupported combine_mode: {combine_mode}")

    score_out = score.astype(np.float32, copy=False)
    if return_diagnostics:
        return score_out, chaos, diagnostics
    return score_out, chaos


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
    rank_mode: str | None = None,
    fix_mode: str | None = None,
    tie_seed: int = 0,
    seed_prefix: str = "",
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    dim = int(dim)
    G = int(G)
    if G <= 0:
        raise ValueError("G must be positive")
    if G > dim:
        raise ValueError(f"G={G} cannot exceed dim={dim}")

    mode = resolve_fix_mode(fix_mode=fix_mode, rank_mode=rank_mode)
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[:dim]
    diagnostics = fixed_rankfusion_diagnostics(rel, fix_mode=mode)

    if combine_mode == "rank_fusion" and diagnostics["constant_fallback_triggered"]:
        seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params or {}))
        chaos = chaos_sequence(seed, dim, str(map_type), dict(params or {})).astype(np.float32, copy=False)
        selected = np.argsort(chaos, kind="mergesort")[:G].astype(np.int64, copy=False)
        if return_diagnostics:
            return selected, diagnostics
        return selected

    score_result = confidence_chaos_scores(
        user_id=user_id,
        ctm_seed=ctm_seed,
        dim=dim,
        reliability=reliability,
        map_type=map_type,
        params=dict(params or {}),
        eta=float(eta),
        combine_mode=combine_mode,
        rank_mode=rank_mode,
        fix_mode=mode,
        tie_seed=int(tie_seed),
        seed_prefix=seed_prefix,
        return_diagnostics=return_diagnostics,
    )
    if return_diagnostics:
        score, _, diagnostics = score_result
        selected = np.argsort(-score, kind="mergesort")[:G].astype(np.int64, copy=False)
        return selected, diagnostics
    score, _ = score_result
    return np.argsort(-score, kind="mergesort")[:G].astype(np.int64, copy=False)
