from __future__ import annotations

from typing import Any

import numpy as np

from .metric_utils import binary_entropy, rank_asc, rank_desc


def compute_embedding_global_stats(embeddings: np.ndarray, split: str) -> dict[str, Any]:
    arr = np.asarray(embeddings, dtype=np.float32)
    abs_arr = np.abs(arr)
    return {
        "split": split,
        "num_samples": int(arr.shape[0]),
        "embedding_dim": int(arr.shape[1]),
        "embedding_mean": float(np.mean(arr)),
        "embedding_std": float(np.std(arr)),
        "embedding_min": float(np.min(arr)),
        "embedding_max": float(np.max(arr)),
        "abs_embedding_mean": float(np.mean(abs_arr)),
        "abs_embedding_std": float(np.std(abs_arr)),
        "abs_embedding_min": float(np.min(abs_arr)),
        "abs_embedding_max": float(np.max(abs_arr)),
    }


def compute_embedding_dim_stats(embeddings: np.ndarray, split: str) -> list[dict[str, Any]]:
    arr = np.asarray(embeddings, dtype=np.float32)
    abs_arr = np.abs(arr)
    return [
        {
            "split": split,
            "dim_index": int(bit_index),
            "dim_mean": float(np.mean(arr[:, bit_index])),
            "dim_std": float(np.std(arr[:, bit_index])),
            "dim_abs_mean": float(np.mean(abs_arr[:, bit_index])),
            "dim_abs_std": float(np.std(abs_arr[:, bit_index])),
            "dim_min": float(np.min(arr[:, bit_index])),
            "dim_max": float(np.max(arr[:, bit_index])),
        }
        for bit_index in range(arr.shape[1])
    ]


def compute_binary_stats(bits: np.ndarray, split: str, entropy_log_base: int = 2) -> dict[str, Any]:
    bit_mean = np.mean(bits, axis=0, dtype=np.float64)
    balance_error = np.abs(bit_mean - 0.5)
    entropy = binary_entropy(bit_mean, log_base=entropy_log_base)
    near_constant = (bit_mean <= 0.01) | (bit_mean >= 0.99)
    all_zero = bit_mean <= 0.0
    all_one = bit_mean >= 1.0
    rows = []
    for bit_index in range(bits.shape[1]):
        rows.append(
            {
                "split": split,
                "bit_index": int(bit_index),
                "bit_mean": float(bit_mean[bit_index]),
                "bit_balance_error": float(balance_error[bit_index]),
                "bit_entropy": float(entropy[bit_index]),
                "near_constant_flag": bool(near_constant[bit_index]),
                "all_zero_flag": bool(all_zero[bit_index]),
                "all_one_flag": bool(all_one[bit_index]),
            }
        )
    return {
        "rows": rows,
        "arrays": {
            "bit_mean": bit_mean,
            "bit_balance_error": balance_error,
            "bit_entropy": entropy,
            "near_constant_flag": near_constant.astype(bool),
            "all_zero_flag": all_zero.astype(bool),
            "all_one_flag": all_one.astype(bool),
        },
        "global": {
            "split": split,
            "entropy_log_base": int(entropy_log_base),
            "bit_mean_global": float(np.mean(bit_mean)),
            "bit_balance_error_mean": float(np.mean(balance_error)),
            "bit_entropy_mean": float(np.mean(entropy)),
            "num_all_zero_bits": int(np.sum(all_zero)),
            "num_all_one_bits": int(np.sum(all_one)),
            "num_near_constant_bits": int(np.sum(near_constant)),
        },
    }


def compute_near_zero_stats(embeddings: np.ndarray, split: str) -> dict[str, Any]:
    abs_arr = np.abs(np.asarray(embeddings, dtype=np.float32))
    ratio_001 = np.mean(abs_arr < 0.01, axis=0, dtype=np.float64)
    ratio_005 = np.mean(abs_arr < 0.05, axis=0, dtype=np.float64)
    ratio_010 = np.mean(abs_arr < 0.10, axis=0, dtype=np.float64)
    ratio_020 = np.mean(abs_arr < 0.20, axis=0, dtype=np.float64)
    abs_mean = np.mean(abs_arr, axis=0, dtype=np.float64)
    abs_std = np.std(abs_arr, axis=0, dtype=np.float64)
    rank_nz_010 = rank_desc(ratio_010)
    rows = []
    for bit_index in range(abs_arr.shape[1]):
        rows.append(
            {
                "split": split,
                "bit_index": int(bit_index),
                "near_zero_ratio_001": float(ratio_001[bit_index]),
                "near_zero_ratio_005": float(ratio_005[bit_index]),
                "near_zero_ratio_010": float(ratio_010[bit_index]),
                "near_zero_ratio_020": float(ratio_020[bit_index]),
                "abs_confidence_mean": float(abs_mean[bit_index]),
                "abs_confidence_std": float(abs_std[bit_index]),
                "rank_near_zero_010": int(rank_nz_010[bit_index]),
            }
        )
    return {
        "rows": rows,
        "arrays": {
            "near_zero_ratio_001": ratio_001,
            "near_zero_ratio_005": ratio_005,
            "near_zero_ratio_010": ratio_010,
            "near_zero_ratio_020": ratio_020,
            "abs_confidence_mean": abs_mean,
            "abs_confidence_std": abs_std,
            "rank_near_zero_010": rank_nz_010,
        },
        "global": {
            "split": split,
            "global_near_zero_ratio_001": float(np.mean(abs_arr < 0.01)),
            "global_near_zero_ratio_005": float(np.mean(abs_arr < 0.05)),
            "global_near_zero_ratio_010": float(np.mean(abs_arr < 0.10)),
            "global_near_zero_ratio_020": float(np.mean(abs_arr < 0.20)),
        },
    }


def compose_per_bit_quality(
    split: str,
    dim_stats: list[dict[str, Any]],
    binary_stats: dict[str, Any],
    near_zero_stats: dict[str, Any],
    genuine_flip_rate: np.ndarray,
    impostor_diff_rate: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    dim_by_bit = {int(row["dim_index"]): row for row in dim_stats}
    binary_arrays = binary_stats["arrays"]
    near_arrays = near_zero_stats["arrays"]
    quality_gap = np.asarray(impostor_diff_rate, dtype=np.float64) - np.asarray(genuine_flip_rate, dtype=np.float64)
    quality_score = (
        np.asarray(impostor_diff_rate, dtype=np.float64)
        - np.asarray(genuine_flip_rate, dtype=np.float64)
        - 0.5 * np.asarray(binary_arrays["bit_balance_error"], dtype=np.float64)
        - 0.5 * np.asarray(near_arrays["near_zero_ratio_010"], dtype=np.float64)
    )
    rank_quality = rank_desc(quality_score)
    rows: list[dict[str, Any]] = []
    for bit_index in range(len(quality_score)):
        dim_row = dim_by_bit[int(bit_index)]
        rows.append(
            {
                "bit_index": int(bit_index),
                "split": split,
                "bit_mean": float(binary_arrays["bit_mean"][bit_index]),
                "bit_balance_error": float(binary_arrays["bit_balance_error"][bit_index]),
                "bit_entropy": float(binary_arrays["bit_entropy"][bit_index]),
                "near_constant_flag": bool(binary_arrays["near_constant_flag"][bit_index]),
                "all_zero_flag": bool(binary_arrays["all_zero_flag"][bit_index]),
                "all_one_flag": bool(binary_arrays["all_one_flag"][bit_index]),
                "abs_confidence_mean": float(near_arrays["abs_confidence_mean"][bit_index]),
                "abs_confidence_std": float(near_arrays["abs_confidence_std"][bit_index]),
                "near_zero_ratio_001": float(near_arrays["near_zero_ratio_001"][bit_index]),
                "near_zero_ratio_005": float(near_arrays["near_zero_ratio_005"][bit_index]),
                "near_zero_ratio_010": float(near_arrays["near_zero_ratio_010"][bit_index]),
                "near_zero_ratio_020": float(near_arrays["near_zero_ratio_020"][bit_index]),
                "genuine_flip_rate": float(genuine_flip_rate[bit_index]),
                "genuine_stability": float(1.0 - genuine_flip_rate[bit_index]),
                "impostor_diff_rate": float(impostor_diff_rate[bit_index]),
                "quality_gap": float(quality_gap[bit_index]),
                "bit_quality_score": float(quality_score[bit_index]),
                "rank_by_quality_score": int(rank_quality[bit_index]),
                "dim_mean": float(dim_row["dim_mean"]),
                "dim_std": float(dim_row["dim_std"]),
                "dim_abs_mean": float(dim_row["dim_abs_mean"]),
                "dim_abs_std": float(dim_row["dim_abs_std"]),
                "dim_min": float(dim_row["dim_min"]),
                "dim_max": float(dim_row["dim_max"]),
            }
        )
    arrays = {
        "quality_gap": quality_gap,
        "bit_quality_score": quality_score,
        "rank_by_quality_score": rank_quality,
        "genuine_flip_rate": np.asarray(genuine_flip_rate, dtype=np.float64),
        "genuine_stability": 1.0 - np.asarray(genuine_flip_rate, dtype=np.float64),
        "impostor_diff_rate": np.asarray(impostor_diff_rate, dtype=np.float64),
        "bit_balance_error": np.asarray(binary_arrays["bit_balance_error"], dtype=np.float64),
        "near_zero_ratio_010": np.asarray(near_arrays["near_zero_ratio_010"], dtype=np.float64),
        "abs_confidence_mean": np.asarray(near_arrays["abs_confidence_mean"], dtype=np.float64),
    }
    return rows, arrays


def merge_train_test_quality(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    train_map = {int(row["bit_index"]): row for row in train_rows}
    test_map = {int(row["bit_index"]): row for row in test_rows}
    merged: list[dict[str, Any]] = []
    for bit_index in sorted(train_map.keys() | test_map.keys()):
        train_row = train_map.get(bit_index, {})
        test_row = test_map.get(bit_index, {})
        train_quality = float(train_row.get("bit_quality_score", np.nan))
        test_quality = float(test_row.get("bit_quality_score", np.nan))
        merged.append(
            {
                "bit_index": int(bit_index),
                "train_genuine_flip_rate": train_row.get("genuine_flip_rate"),
                "test_genuine_flip_rate": test_row.get("genuine_flip_rate"),
                "train_impostor_diff_rate": train_row.get("impostor_diff_rate"),
                "test_impostor_diff_rate": test_row.get("impostor_diff_rate"),
                "train_near_zero_ratio_010": train_row.get("near_zero_ratio_010"),
                "test_near_zero_ratio_010": test_row.get("near_zero_ratio_010"),
                "train_abs_confidence_mean": train_row.get("abs_confidence_mean"),
                "test_abs_confidence_mean": test_row.get("abs_confidence_mean"),
                "train_quality_score": train_quality,
                "test_quality_score": test_quality,
                "quality_score_mean": float(np.nanmean([train_quality, test_quality])),
                "quality_score_delta_train_test": float(train_quality - test_quality),
                "train_bit_balance_error": train_row.get("bit_balance_error"),
                "test_bit_balance_error": test_row.get("bit_balance_error"),
            }
        )
    return merged


def build_bad_bit_report(test_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, set[int]], dict[int, int]]:
    rows_by_bit = {int(row["bit_index"]): row for row in test_rows}
    bit_indices = np.asarray(sorted(rows_by_bit.keys()), dtype=np.int64)
    genuine_flip = np.asarray([float(rows_by_bit[int(i)]["genuine_flip_rate"]) for i in bit_indices], dtype=np.float64)
    impostor_diff = np.asarray([float(rows_by_bit[int(i)]["impostor_diff_rate"]) for i in bit_indices], dtype=np.float64)
    near_zero = np.asarray([float(rows_by_bit[int(i)]["near_zero_ratio_010"]) for i in bit_indices], dtype=np.float64)
    quality = np.asarray([float(rows_by_bit[int(i)]["bit_quality_score"]) for i in bit_indices], dtype=np.float64)

    top50_flip = bit_indices[np.argsort(-genuine_flip, kind="mergesort")[:50]]
    top100_flip = bit_indices[np.argsort(-genuine_flip, kind="mergesort")[:100]]
    bottom50_imp = bit_indices[np.argsort(impostor_diff, kind="mergesort")[:50]]
    bottom100_imp = bit_indices[np.argsort(impostor_diff, kind="mergesort")[:100]]
    top50_nz = bit_indices[np.argsort(-near_zero, kind="mergesort")[:50]]
    top100_nz = bit_indices[np.argsort(-near_zero, kind="mergesort")[:100]]
    bottom50_quality = bit_indices[np.argsort(quality, kind="mergesort")[:50]]
    bottom100_quality = bit_indices[np.argsort(quality, kind="mergesort")[:100]]

    category_map = {
        "high_genuine_flip_top50": top50_flip,
        "low_impostor_diff_bottom50": bottom50_imp,
        "high_near_zero_010_top50": top50_nz,
        "low_quality_score_bottom50": bottom50_quality,
    }
    membership: dict[int, int] = {}
    for indices in category_map.values():
        for bit_index in indices.tolist():
            membership[int(bit_index)] = membership.get(int(bit_index), 0) + 1

    report_rows: list[dict[str, Any]] = []
    for category, indices in category_map.items():
        for rank, bit_index in enumerate(indices.tolist(), start=1):
            base = rows_by_bit[int(bit_index)]
            report_rows.append(
                {
                    "category": category,
                    "rank": int(rank),
                    "bit_index": int(bit_index),
                    "genuine_flip_rate": base["genuine_flip_rate"],
                    "impostor_diff_rate": base["impostor_diff_rate"],
                    "near_zero_ratio_010": base["near_zero_ratio_010"],
                    "bit_balance_error": base["bit_balance_error"],
                    "abs_confidence_mean": base["abs_confidence_mean"],
                    "bit_quality_score": base["bit_quality_score"],
                    "multi_bad_count": int(membership.get(int(bit_index), 0)),
                    "is_high_genuine_flip_top50": bool(int(bit_index) in set(top50_flip.tolist())),
                    "is_low_impostor_diff_bottom50": bool(int(bit_index) in set(bottom50_imp.tolist())),
                    "is_high_near_zero_top50": bool(int(bit_index) in set(top50_nz.tolist())),
                    "is_low_quality_top50": bool(int(bit_index) in set(bottom50_quality.tolist())),
                    "notes": "based_on=test split",
                }
            )

    bad_sets = {
        "high_flip_top50": set(map(int, top50_flip.tolist())),
        "high_flip_top100": set(map(int, top100_flip.tolist())),
        "low_impdiff_bottom50": set(map(int, bottom50_imp.tolist())),
        "low_impdiff_bottom100": set(map(int, bottom100_imp.tolist())),
        "near_zero_top50": set(map(int, top50_nz.tolist())),
        "near_zero_top100": set(map(int, top100_nz.tolist())),
        "low_quality_bottom50": set(map(int, bottom50_quality.tolist())),
        "low_quality_bottom100": set(map(int, bottom100_quality.tolist())),
    }
    bad_sets["bad_union"] = set().union(
        bad_sets["high_flip_top50"],
        bad_sets["low_impdiff_bottom50"],
        bad_sets["near_zero_top50"],
        bad_sets["low_quality_bottom50"],
    )
    return report_rows, bad_sets, membership

