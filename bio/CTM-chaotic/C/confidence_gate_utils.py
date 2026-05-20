from __future__ import annotations

from typing import Any

import numpy as np

from chaos_sequence_utils import chaos_sequence, stable_hash_to_float_seed
from confidence_selector_utils import normalize_score


EPS = 1e-6


def mean_normalize_confidence(confidence: np.ndarray) -> np.ndarray:
    values = np.asarray(confidence, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.clip(values, a_min=EPS, a_max=None)
    if values.ndim == 1:
        return (values / (float(np.mean(values)) + EPS)).astype(np.float32, copy=False)
    if values.ndim == 2:
        return (values / (np.mean(values, axis=1, keepdims=True) + EPS)).astype(np.float32, copy=False)
    raise ValueError(f"confidence must be 1D or 2D, got shape={values.shape}")


def _rank01(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.size <= 1:
        return np.full(x.shape, 0.5, dtype=np.float32)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return (ranks / float(order.size - 1)).astype(np.float32, copy=False)


def _clip_gate(gate: np.ndarray) -> np.ndarray:
    gate = np.asarray(gate, dtype=np.float32)
    gate = np.nan_to_num(gate, nan=1.0, posinf=1.5, neginf=0.5)
    return np.clip(gate, 0.5, 1.5).astype(np.float32, copy=False)


def autocorr_lag1(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return 0.0
    left = x[:-1]
    right = x[1:]
    if float(np.std(left)) <= EPS or float(np.std(right)) <= EPS:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def build_chaos_sequence_for_gate(
    user_id: str,
    ctm_seed: str,
    dim: int,
    map_type: str,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params or {}), "confidence_gate")
    return chaos_sequence(seed, int(dim), str(map_type), dict(params or {})).astype(np.float32, copy=False)


def build_chaos_gate(
    user_id: str,
    ctm_seed: str,
    dim: int,
    selected_bits: np.ndarray,
    map_type: str,
    params: dict[str, Any] | None,
    gate_strength: float,
    gate_centered: bool = True,
) -> np.ndarray:
    selected = np.asarray(selected_bits, dtype=np.int64)
    seq = build_chaos_sequence_for_gate(user_id, ctm_seed, dim, map_type, params)[selected]
    if gate_centered:
        gate = 1.0 + float(gate_strength) * (seq - 0.5)
    else:
        gate = 1.0 + float(gate_strength) * seq
    return _clip_gate(gate)


def build_reliability_gate(
    selected_bits: np.ndarray,
    reliability: np.ndarray,
    gate_strength: float,
    mode: str,
) -> np.ndarray:
    selected = np.asarray(selected_bits, dtype=np.int64)
    rel_selected = np.asarray(reliability, dtype=np.float32)[selected]
    mode = str(mode)
    if mode == "reliability_linear":
        rel = normalize_score(rel_selected)
        gate = 1.0 + float(gate_strength) * (rel - 0.5)
    elif mode == "reliability_rank":
        rel = _rank01(rel_selected)
        gate = 1.0 + float(gate_strength) * (rel - 0.5)
    elif mode == "reliability_soft":
        rel = normalize_score(rel_selected)
        gate = np.exp(float(gate_strength) * (rel - float(np.mean(rel))))
        gate = gate / (float(np.mean(gate)) + EPS)
    else:
        raise ValueError(f"unsupported reliability gate mode: {mode}")
    return _clip_gate(gate)


def build_hybrid_gate(
    user_id: str,
    ctm_seed: str,
    dim: int,
    selected_bits: np.ndarray,
    reliability: np.ndarray,
    map_type: str,
    params: dict[str, Any] | None,
    gate_strength: float,
    beta: float,
    mode: str,
) -> np.ndarray:
    selected = np.asarray(selected_bits, dtype=np.int64)
    rel = normalize_score(np.asarray(reliability, dtype=np.float32)[selected])
    chaos = normalize_score(build_chaos_sequence_for_gate(user_id, ctm_seed, dim, map_type, params)[selected])
    beta = float(beta)
    mode = str(mode)
    if mode == "multiplicative":
        gate = (1.0 + float(gate_strength) * (rel - 0.5)) * (1.0 + beta * (chaos - 0.5))
    elif mode == "convex":
        score = (1.0 - beta) * rel + beta * chaos
        gate = 1.0 + float(gate_strength) * (score - 0.5)
    elif mode == "rank_fusion_gate":
        rel_rank = _rank01(rel)
        chaos_rank = _rank01(chaos)
        score = (1.0 - beta) * rel_rank + beta * chaos_rank
        gate = 1.0 + float(gate_strength) * (score - 0.5)
    else:
        raise ValueError(f"unsupported hybrid gate mode: {mode}")
    return _clip_gate(gate)
