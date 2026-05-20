from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from metric_utils import pairwise_binary_metrics


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
SEED_PREFIXES = ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]
_CHAOS_SEQUENCE_CACHE: dict[tuple[str, str, int, int, int], np.ndarray] = {}


def resolve_existing_path(primary: str | Path, fallback: str | Path | None = None) -> tuple[Path, bool]:
    primary_path = Path(primary)
    if primary_path.exists():
        return primary_path.resolve(), False
    if fallback is None:
        return primary_path.resolve(), False
    fallback_path = Path(fallback)
    return fallback_path.resolve(), True


def read_stage0_quality_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(rows, key=lambda row: int(row["bit_index"]))


def stage0_feature_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            [
                float(row["bit_mean"]) - 0.5,
                float(row["near_zero_ratio_010"]),
                float(row["genuine_flip_rate"]),
                0.5 - float(row["impostor_diff_rate"]),
                float(row["abs_confidence_mean"]),
            ]
            for row in rows
        ],
        dtype=np.float32,
    )


def stage0_feature_context(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "bit_mean": np.asarray([float(row["bit_mean"]) for row in rows], dtype=np.float32),
        "near_zero_ratio_010": np.asarray([float(row["near_zero_ratio_010"]) for row in rows], dtype=np.float32),
        "genuine_flip_rate": np.asarray([float(row["genuine_flip_rate"]) for row in rows], dtype=np.float32),
        "impostor_diff_rate": np.asarray([float(row["impostor_diff_rate"]) for row in rows], dtype=np.float32),
        "abs_confidence_mean": np.asarray([float(row["abs_confidence_mean"]) for row in rows], dtype=np.float32),
    }


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    out = np.empty(arr.shape[0], dtype=np.float64)
    out[order] = np.arange(arr.shape[0], dtype=np.float64)
    return out / float(arr.shape[0] - 1)


def normalize_score(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-6:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


def average_rank_desc(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and abs(float(sorted_arr[end]) - float(sorted_arr[start])) <= 1e-12:
            end += 1
        ranks[order[start:end]] = 0.5 * float(start + end - 1)
        start = end
    return ranks


def rank_desc_current(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def _canonical_item(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash_to_float_seed(*items: Any) -> float:
    payload = "||".join(_canonical_item(item) for item in items).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    seed = (value + 0.5) / float(1 << 128)
    return float(np.clip(seed, 1e-6, 1.0 - 1e-6))


def chebyshev_sequence(seed: float, length: int, order: int, burn_in: int) -> np.ndarray:
    x = 2.0 * float(np.clip(seed, 1e-6, 1.0 - 1e-6)) - 1.0
    x = float(np.clip(x, -1.0 + 1e-6, 1.0 - 1e-6))
    out = np.empty(int(length), dtype=np.float64)
    for step in range(int(burn_in) + int(length)):
        x = float(np.cos(int(order) * np.arccos(np.clip(x, -1.0, 1.0))))
        x = float(np.clip(x, -1.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = 0.5 * (x + 1.0)
    return out.astype(np.float32, copy=False)


def chaos_sequence(user_id: str, ctm_seed: str, dim: int, *, order: int, burn_in: int) -> np.ndarray:
    key = (str(user_id), str(ctm_seed), int(dim), int(order), int(burn_in))
    if key not in _CHAOS_SEQUENCE_CACHE:
        params = {"order": int(order), "burn_in": int(burn_in)}
        seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", params)
        _CHAOS_SEQUENCE_CACHE[key] = chebyshev_sequence(seed, int(dim), order=int(order), burn_in=int(burn_in))
    return _CHAOS_SEQUENCE_CACHE[key]


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


def select_confidence_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    G: int,
    reliability: np.ndarray,
    *,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=int(order), burn_in=int(burn_in))
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(G)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(G)].astype(np.int64, copy=False)


def compute_reliability_score(
    confidence_mean: np.ndarray,
    genuine_flip_rate: np.ndarray,
    *,
    w_conf: float = 0.3,
    w_stab: float = 0.7,
) -> np.ndarray:
    conf_rank = rank_percentile(np.asarray(confidence_mean, dtype=np.float64))
    stab_rank = rank_percentile(1.0 - np.asarray(genuine_flip_rate, dtype=np.float64))
    return rank_percentile(float(w_conf) * conf_rank + float(w_stab) * stab_rank).astype(np.float32, copy=False)


def compute_binary_stats(bits: np.ndarray) -> dict[str, np.ndarray]:
    bit_mean = np.mean(bits, axis=0, dtype=np.float64)
    bit_balance_error = np.abs(bit_mean - 0.5)
    return {
        "bit_mean": bit_mean,
        "bit_balance_error": bit_balance_error,
    }


def compute_near_zero_stats(q_values: np.ndarray) -> dict[str, np.ndarray]:
    abs_q = np.abs(np.asarray(q_values, dtype=np.float32))
    return {
        "near_zero_ratio_001": np.mean(abs_q < 0.01, axis=0, dtype=np.float64),
        "near_zero_ratio_005": np.mean(abs_q < 0.05, axis=0, dtype=np.float64),
        "near_zero_ratio_010": np.mean(abs_q < 0.10, axis=0, dtype=np.float64),
        "near_zero_ratio_020": np.mean(abs_q < 0.20, axis=0, dtype=np.float64),
        "abs_confidence_mean": np.mean(abs_q, axis=0, dtype=np.float64),
        "abs_confidence_std": np.std(abs_q, axis=0, dtype=np.float64),
    }


def compute_per_bit_quality_rows(
    q_values: np.ndarray,
    hard_bits: np.ndarray,
    genuine_pair_pack: dict[str, Any],
    impostor_pair_pack: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    binary_stats = compute_binary_stats(hard_bits)
    near_zero_stats = compute_near_zero_stats(q_values)
    genuine_metrics = pairwise_binary_metrics(hard_bits, genuine_pair_pack["a"], genuine_pair_pack["b"])
    impostor_metrics = pairwise_binary_metrics(hard_bits, impostor_pair_pack["a"], impostor_pair_pack["b"])
    genuine_flip_rate = np.asarray(genuine_metrics["mismatch_rate"], dtype=np.float64)
    impostor_diff_rate = np.asarray(impostor_metrics["mismatch_rate"], dtype=np.float64)
    quality_gap = impostor_diff_rate - genuine_flip_rate
    quality_score = quality_gap - 0.5 * binary_stats["bit_balance_error"] - 0.5 * near_zero_stats["near_zero_ratio_010"]

    rows: list[dict[str, Any]] = []
    for bit_index in range(hard_bits.shape[1]):
        rows.append(
            {
                "bit_index": int(bit_index),
                "bit_mean": float(binary_stats["bit_mean"][bit_index]),
                "bit_balance_error": float(binary_stats["bit_balance_error"][bit_index]),
                "near_zero_ratio_001": float(near_zero_stats["near_zero_ratio_001"][bit_index]),
                "near_zero_ratio_005": float(near_zero_stats["near_zero_ratio_005"][bit_index]),
                "near_zero_ratio_010": float(near_zero_stats["near_zero_ratio_010"][bit_index]),
                "near_zero_ratio_020": float(near_zero_stats["near_zero_ratio_020"][bit_index]),
                "abs_confidence_mean": float(near_zero_stats["abs_confidence_mean"][bit_index]),
                "abs_confidence_std": float(near_zero_stats["abs_confidence_std"][bit_index]),
                "genuine_flip_rate": float(genuine_flip_rate[bit_index]),
                "impostor_diff_rate": float(impostor_diff_rate[bit_index]),
                "quality_gap": float(quality_gap[bit_index]),
                "bit_quality_score": float(quality_score[bit_index]),
            }
        )

    arrays = {
        "bit_mean": np.asarray(binary_stats["bit_mean"], dtype=np.float64),
        "bit_balance_error": np.asarray(binary_stats["bit_balance_error"], dtype=np.float64),
        "near_zero_ratio_010": np.asarray(near_zero_stats["near_zero_ratio_010"], dtype=np.float64),
        "abs_confidence_mean": np.asarray(near_zero_stats["abs_confidence_mean"], dtype=np.float64),
        "genuine_flip_rate": genuine_flip_rate,
        "impostor_diff_rate": impostor_diff_rate,
        "quality_gap": quality_gap,
        "bit_quality_score": quality_score,
    }
    return rows, arrays


def summarize_quality_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "bit_balance_mean": math.nan,
            "near_zero_ratio_010_after": math.nan,
            "genuine_flip_mean_after": math.nan,
            "impostor_diff_mean_after": math.nan,
        }
    return {
        "bit_balance_mean": float(np.mean([float(row["bit_balance_error"]) for row in rows])),
        "near_zero_ratio_010_after": float(np.mean([float(row["near_zero_ratio_010"]) for row in rows])),
        "genuine_flip_mean_after": float(np.mean([float(row["genuine_flip_rate"]) for row in rows])),
        "impostor_diff_mean_after": float(np.mean([float(row["impostor_diff_rate"]) for row in rows])),
    }
