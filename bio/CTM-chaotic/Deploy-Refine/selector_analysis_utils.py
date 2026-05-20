from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def seed_ids_to_string(seed_ids: list[int]) -> str:
    if not seed_ids:
        return ""
    contiguous = seed_ids == list(range(seed_ids[0], seed_ids[-1] + 1))
    if contiguous:
        return f"{seed_ids[0]}..{seed_ids[-1]}"
    return ",".join(str(item) for item in seed_ids)


def mean_overlap(indices_a: np.ndarray, indices_b: np.ndarray, G: int) -> float:
    return float(np.intersect1d(indices_a, indices_b, assume_unique=False).size / float(max(int(G), 1)))


def selection_frequency(selected_lists: list[np.ndarray], dim: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros(int(dim), dtype=np.float64)
    for selected in selected_lists:
        counts[np.asarray(selected, dtype=np.int64)] += 1.0
    denom = float(max(len(selected_lists), 1))
    return counts, counts / denom


def block_ratio_stats(counts: np.ndarray, block_size: int = 128) -> dict[str, float]:
    counts = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(counts))
    if total <= 0.0:
        total = 1.0
    out = {
        "selected_low_0_255_ratio": float(np.sum(counts[:256]) / total),
        "selected_mid_256_767_ratio": float(np.sum(counts[256:768]) / total),
        "selected_high_768_1023_ratio": float(np.sum(counts[768:1024]) / total),
    }
    for start in range(0, int(counts.size), int(block_size)):
        end = min(start + int(block_size), int(counts.size))
        out[f"selected_block_{start}_{end - 1}_ratio"] = float(np.sum(counts[start:end]) / total)
    return out


def selected_index_stats(selected_lists: list[np.ndarray], dim: int) -> dict[str, float]:
    if not selected_lists:
        stats = {
            "selected_index_mean": math.nan,
            "selected_index_std": math.nan,
            "selected_index_min": math.nan,
            "selected_index_max": math.nan,
        }
        stats.update(block_ratio_stats(np.zeros(int(dim), dtype=np.float64)))
        return stats

    flat = np.concatenate([np.asarray(item, dtype=np.int64) for item in selected_lists]).astype(np.float64, copy=False)
    counts, _ = selection_frequency(selected_lists, dim=dim)
    stats = {
        "selected_index_mean": float(np.mean(flat)),
        "selected_index_std": float(np.std(flat)),
        "selected_index_min": float(np.min(flat)),
        "selected_index_max": float(np.max(flat)),
    }
    stats.update(block_ratio_stats(counts))
    return stats


def frequency_weighted_mean(values: np.ndarray, counts: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    weights = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(weights))
    if total <= 0.0:
        return math.nan
    return float(np.sum(arr * weights) / total)


def selected_quality_summary(profile_rows: list[dict[str, Any]], counts: np.ndarray) -> dict[str, float]:
    arrays = {
        key: np.asarray([float(row.get(key, math.nan)) for row in profile_rows], dtype=np.float64)
        for key in profile_rows[0].keys()
        if key != "bit_index"
    }
    return {
        "selected_train_confidence_mean": frequency_weighted_mean(arrays["train_confidence_mean"], counts),
        "selected_test_confidence_mean": frequency_weighted_mean(arrays["test_confidence_mean"], counts),
        "selected_train_genuine_flip_mean": frequency_weighted_mean(arrays["train_genuine_flip_rate"], counts),
        "selected_test_genuine_flip_mean": frequency_weighted_mean(arrays["test_genuine_flip_rate"], counts),
        "selected_train_impostor_diff_mean": frequency_weighted_mean(arrays["train_impostor_diff_rate"], counts),
        "selected_test_impostor_diff_mean": frequency_weighted_mean(arrays["test_impostor_diff_rate"], counts),
        "selected_train_bit_variance_mean": frequency_weighted_mean(arrays["train_bit_variance"], counts),
        "selected_test_bit_variance_mean": frequency_weighted_mean(arrays["test_bit_variance"], counts),
        "selected_train_bit_balance_mean": frequency_weighted_mean(arrays["train_bit_balance_score"], counts),
        "selected_test_bit_balance_mean": frequency_weighted_mean(arrays["test_bit_balance_score"], counts),
        "selected_train_positive_ratio_mean": frequency_weighted_mean(arrays["train_positive_ratio"], counts),
        "selected_test_positive_ratio_mean": frequency_weighted_mean(arrays["test_positive_ratio"], counts),
        "selected_stable_discriminative_score_mean": frequency_weighted_mean(
            arrays["train_stable_discriminative_score"], counts
        ),
        "selected_confidence_mean": frequency_weighted_mean(arrays["test_confidence_mean"], counts),
        "selected_genuine_flip_mean": frequency_weighted_mean(arrays["test_genuine_flip_rate"], counts),
        "selected_impostor_diff_mean": frequency_weighted_mean(arrays["test_impostor_diff_rate"], counts),
        "selected_variance_mean": frequency_weighted_mean(arrays["test_bit_variance"], counts),
    }


def overlap_mean(selected_lists: list[np.ndarray], reference_lists: list[np.ndarray], G: int) -> float:
    if not selected_lists or not reference_lists or len(selected_lists) != len(reference_lists):
        return math.nan
    values = [
        mean_overlap(np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64), int(G))
        for left, right in zip(selected_lists, reference_lists)
    ]
    return float(np.mean(values)) if values else math.nan


def wide_frequency_columns(counts: np.ndarray, frequencies: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for bit_index, value in enumerate(np.asarray(counts, dtype=np.float64)):
        out[f"selected_bit_count_{bit_index}"] = float(value)
    for bit_index, value in enumerate(np.asarray(frequencies, dtype=np.float64)):
        out[f"selected_frequency_{bit_index}"] = float(value)
    return out


def original_space_counts_from_permuted(counts_in_permuted_space: np.ndarray, perm: np.ndarray) -> np.ndarray:
    counts_perm = np.asarray(counts_in_permuted_space, dtype=np.float64)
    perm_arr = np.asarray(perm, dtype=np.int64)
    out = np.zeros_like(counts_perm)
    out[perm_arr] = counts_perm
    return out


def block_rows(
    selector_name: str,
    counts: np.ndarray,
    profile_rows: list[dict[str, Any]],
    block_size: int = 128,
) -> list[dict[str, Any]]:
    arrays = {
        key: np.asarray([float(row.get(key, math.nan)) for row in profile_rows], dtype=np.float64)
        for key in profile_rows[0].keys()
        if key != "bit_index"
    }
    total = float(np.sum(counts))
    if total <= 0.0:
        total = 1.0
    rows: list[dict[str, Any]] = []
    for start in range(0, int(counts.size), int(block_size)):
        end = min(start + int(block_size), int(counts.size))
        block_counts = counts[start:end]
        block_total = float(np.sum(block_counts))
        denom = block_total if block_total > 0.0 else 1.0
        rows.append(
            {
                "selector_name": str(selector_name),
                "block_label": f"{start}_{end - 1}",
                "block_start": int(start),
                "block_end": int(end - 1),
                "selected_count": float(block_total),
                "selected_ratio": float(block_total / total),
                "train_confidence_mean": float(np.sum(arrays["train_confidence_mean"][start:end] * block_counts) / denom),
                "test_confidence_mean": float(np.sum(arrays["test_confidence_mean"][start:end] * block_counts) / denom),
                "train_genuine_flip_mean": float(
                    np.sum(arrays["train_genuine_flip_rate"][start:end] * block_counts) / denom
                ),
                "test_genuine_flip_mean": float(
                    np.sum(arrays["test_genuine_flip_rate"][start:end] * block_counts) / denom
                ),
                "train_impostor_diff_mean": float(
                    np.sum(arrays["train_impostor_diff_rate"][start:end] * block_counts) / denom
                ),
                "test_impostor_diff_mean": float(
                    np.sum(arrays["test_impostor_diff_rate"][start:end] * block_counts) / denom
                ),
                "train_stable_discriminative_score_mean": float(
                    np.sum(arrays["train_stable_discriminative_score"][start:end] * block_counts) / denom
                ),
                "test_stable_discriminative_score_mean": float(
                    np.sum(arrays["test_stable_discriminative_score"][start:end] * block_counts) / denom
                ),
            }
        )
    return rows


def json_text(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)
