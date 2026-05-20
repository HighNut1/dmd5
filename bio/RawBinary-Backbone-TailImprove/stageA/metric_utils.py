from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import numpy as np

from embedding_loader import LoadedEmbeddingSplit

try:
    from sklearn.metrics import auc, roc_curve
except Exception:  # pragma: no cover
    auc = None
    roc_curve = None


def hard_sign_binary(embeddings: np.ndarray) -> np.ndarray:
    return (np.asarray(embeddings, dtype=np.float32) >= 0.0).astype(np.uint8, copy=False)


def summarize_array(values: np.ndarray) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
            "median": math.nan,
            "num": 0,
        }
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "num": int(arr.size),
    }


def compute_roc_eer_threshold(
    positive_distances: np.ndarray,
    negative_distances: np.ndarray,
) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}

    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32, copy=False)

    if roc_curve is not None and auc is not None:
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        return {
            "eer": float(fpr[idx]),
            "auc": float(auc(fpr, tpr)),
            "eer_threshold": float(-thresholds[idx]),
        }

    thresholds = np.unique(np.concatenate([positive, negative]))
    best_gap = math.inf
    best_fpr = math.nan
    best_threshold = math.nan
    for threshold in thresholds.tolist():
        fpr = float(np.mean(negative <= threshold))
        fnr = float(np.mean(positive > threshold))
        gap = abs(fpr - fnr)
        if gap < best_gap:
            best_gap = gap
            best_fpr = fpr
            best_threshold = float(threshold)
    return {"eer": best_fpr, "auc": math.nan, "eer_threshold": best_threshold}


def grouped_indices(split_data: LoadedEmbeddingSplit) -> OrderedDict[str, list[int]]:
    if split_data.user_ids is None:
        return OrderedDict()
    order_ids = split_data.order_ids if split_data.order_ids is not None else np.arange(split_data.num_samples, dtype=np.int64)
    paths = split_data.paths if split_data.paths is not None else np.asarray(["" for _ in range(split_data.num_samples)], dtype=object)
    grouped: dict[str, list[int]] = {}
    for idx, user_id in enumerate(np.asarray(split_data.user_ids).tolist()):
        grouped.setdefault(str(user_id), []).append(idx)
    ordered = OrderedDict()
    for user_id in sorted(grouped.keys()):
        ordered[user_id] = sorted(grouped[user_id], key=lambda idx: (int(order_ids[idx]), str(paths[idx]), int(idx)))
    return ordered


def build_frozen_eval_pairs(split_data: LoadedEmbeddingSplit) -> dict[str, Any]:
    groups = grouped_indices(split_data)
    genuine_pairs: list[tuple[int, int]] = []
    impostor_pairs: list[tuple[int, int]] = []
    enrollment = {user_id: indices[0] for user_id, indices in groups.items() if len(indices) >= 2}
    for target_user, indices in groups.items():
        if len(indices) < 2:
            continue
        enroll_idx = enrollment[target_user]
        for probe_idx in indices[1:]:
            genuine_pairs.append((enroll_idx, probe_idx))
        for other_user, other_indices in groups.items():
            if other_user == target_user or len(other_indices) < 2:
                continue
            for probe_idx in other_indices[1:]:
                impostor_pairs.append((enroll_idx, probe_idx))

    genuine_arr = np.asarray(genuine_pairs, dtype=np.int32) if genuine_pairs else np.empty((0, 2), dtype=np.int32)
    impostor_arr = np.asarray(impostor_pairs, dtype=np.int32) if impostor_pairs else np.empty((0, 2), dtype=np.int32)
    return {
        "protocol": "frozen_protocol_gate",
        "groups": groups,
        "genuine": {
            "a": genuine_arr[:, 0] if genuine_arr.size else np.asarray([], dtype=np.int32),
            "b": genuine_arr[:, 1] if genuine_arr.size else np.asarray([], dtype=np.int32),
            "num_pairs": int(genuine_arr.shape[0]),
        },
        "impostor": {
            "a": impostor_arr[:, 0] if impostor_arr.size else np.asarray([], dtype=np.int32),
            "b": impostor_arr[:, 1] if impostor_arr.size else np.asarray([], dtype=np.int32),
            "num_pairs": int(impostor_arr.shape[0]),
        },
    }


def build_all_pairs(split_data: LoadedEmbeddingSplit) -> dict[str, Any]:
    groups = grouped_indices(split_data)
    genuine_pairs: list[tuple[int, int]] = []
    impostor_pairs: list[tuple[int, int]] = []

    group_items = list(groups.items())
    for _, indices in group_items:
        for left in range(len(indices)):
            for right in range(left + 1, len(indices)):
                genuine_pairs.append((indices[left], indices[right]))

    for left in range(len(group_items)):
        _, left_indices = group_items[left]
        for right in range(left + 1, len(group_items)):
            _, right_indices = group_items[right]
            for idx_a in left_indices:
                for idx_b in right_indices:
                    impostor_pairs.append((idx_a, idx_b))

    genuine_arr = np.asarray(genuine_pairs, dtype=np.int32) if genuine_pairs else np.empty((0, 2), dtype=np.int32)
    impostor_arr = np.asarray(impostor_pairs, dtype=np.int32) if impostor_pairs else np.empty((0, 2), dtype=np.int32)
    return {
        "protocol": "all_pairs",
        "groups": groups,
        "genuine": {
            "a": genuine_arr[:, 0] if genuine_arr.size else np.asarray([], dtype=np.int32),
            "b": genuine_arr[:, 1] if genuine_arr.size else np.asarray([], dtype=np.int32),
            "num_pairs": int(genuine_arr.shape[0]),
        },
        "impostor": {
            "a": impostor_arr[:, 0] if impostor_arr.size else np.asarray([], dtype=np.int32),
            "b": impostor_arr[:, 1] if impostor_arr.size else np.asarray([], dtype=np.int32),
            "num_pairs": int(impostor_arr.shape[0]),
        },
    }


def pairwise_hamming_distances(
    bits: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    batch_size: int = 8192,
) -> np.ndarray:
    num_pairs = int(pair_a.shape[0])
    distances = np.empty(num_pairs, dtype=np.float32)
    for start in range(0, num_pairs, batch_size):
        end = min(num_pairs, start + batch_size)
        mismatch = bits[pair_a[start:end]] != bits[pair_b[start:end]]
        distances[start:end] = np.mean(mismatch, axis=1, dtype=np.float32)
    return distances


def _percentile(arr: np.ndarray, value: float) -> float:
    return math.nan if arr.size == 0 else float(np.percentile(arr, value))


def summarize_distance_metrics(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray,
) -> dict[str, Any]:
    genuine = np.asarray(genuine_distances, dtype=np.float64)
    impostor = np.asarray(impostor_distances, dtype=np.float64)
    roc = compute_roc_eer_threshold(genuine, impostor)
    return {
        "genuine_mean": float(np.mean(genuine)) if genuine.size else math.nan,
        "genuine_std": float(np.std(genuine)) if genuine.size else math.nan,
        "genuine_p50": _percentile(genuine, 50),
        "genuine_p75": _percentile(genuine, 75),
        "genuine_p90": _percentile(genuine, 90),
        "genuine_p95": _percentile(genuine, 95),
        "genuine_p99": _percentile(genuine, 99),
        "impostor_mean": float(np.mean(impostor)) if impostor.size else math.nan,
        "impostor_std": float(np.std(impostor)) if impostor.size else math.nan,
        "impostor_p1": _percentile(impostor, 1),
        "impostor_p5": _percentile(impostor, 5),
        "impostor_p10": _percentile(impostor, 10),
        "impostor_p25": _percentile(impostor, 25),
        "impostor_p50": _percentile(impostor, 50),
        "gap": (float(np.mean(impostor)) - float(np.mean(genuine))) if genuine.size and impostor.size else math.nan,
        "overlap_proxy": (_percentile(genuine, 95) - _percentile(impostor, 5)) if genuine.size and impostor.size else math.nan,
        "auc": roc["auc"],
        "eer": roc["eer"],
        "eer_threshold": roc["eer_threshold"],
        "genuine_top1_mean": float(np.mean(np.sort(genuine)[-max(1, int(math.ceil(0.01 * genuine.size))):])) if genuine.size else math.nan,
        "genuine_top5_mean": float(np.mean(np.sort(genuine)[-max(1, int(math.ceil(0.05 * genuine.size))):])) if genuine.size else math.nan,
        "impostor_bottom1_mean": float(np.mean(np.sort(impostor)[: max(1, int(math.ceil(0.01 * impostor.size)))])) if impostor.size else math.nan,
        "impostor_bottom5_mean": float(np.mean(np.sort(impostor)[: max(1, int(math.ceil(0.05 * impostor.size)))])) if impostor.size else math.nan,
    }


def evaluate_pair_pack(bits: np.ndarray, pair_pack: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    genuine = pairwise_hamming_distances(bits, pair_pack["genuine"]["a"], pair_pack["genuine"]["b"])
    impostor = pairwise_hamming_distances(bits, pair_pack["impostor"]["a"], pair_pack["impostor"]["b"])
    summary = summarize_distance_metrics(genuine, impostor)
    summary["num_genuine_pairs"] = int(genuine.size)
    summary["num_impostor_pairs"] = int(impostor.size)
    return summary, genuine, impostor


def compute_exact_per_bit_quality(
    split: str,
    q_values: np.ndarray,
    hard_bits: np.ndarray,
    split_data: LoadedEmbeddingSplit,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, int]]:
    q = np.asarray(q_values, dtype=np.float32)
    bits = np.asarray(hard_bits, dtype=np.uint8)
    groups = grouped_indices(split_data)
    dim = int(bits.shape[1])

    bit_mean = np.mean(bits, axis=0, dtype=np.float64)
    bit_balance_error = np.abs(bit_mean - 0.5)
    abs_q = np.abs(q).astype(np.float64, copy=False)
    near_zero_ratio_010 = np.mean(abs_q < 0.10, axis=0, dtype=np.float64)
    abs_confidence_mean = np.mean(abs_q, axis=0, dtype=np.float64)

    user_ones: list[np.ndarray] = []
    user_sizes: list[int] = []
    genuine_pairs_total = 0
    genuine_mismatch = np.zeros(dim, dtype=np.float64)
    for indices in groups.values():
        group_bits = bits[np.asarray(indices, dtype=np.int64)]
        n = int(group_bits.shape[0])
        if n < 2:
            continue
        ones = np.sum(group_bits, axis=0, dtype=np.float64)
        zeros = float(n) - ones
        user_ones.append(ones)
        user_sizes.append(n)
        genuine_mismatch += ones * zeros
        genuine_pairs_total += n * (n - 1) // 2

    if genuine_pairs_total > 0:
        genuine_flip_rate = genuine_mismatch / float(genuine_pairs_total)
    else:
        genuine_flip_rate = np.full(dim, np.nan, dtype=np.float64)

    impostor_pairs_total = 0
    impostor_mismatch = np.zeros(dim, dtype=np.float64)
    for left in range(len(user_ones)):
        ones_left = user_ones[left]
        n_left = int(user_sizes[left])
        zeros_left = float(n_left) - ones_left
        for right in range(left + 1, len(user_ones)):
            ones_right = user_ones[right]
            n_right = int(user_sizes[right])
            zeros_right = float(n_right) - ones_right
            impostor_mismatch += ones_left * zeros_right + zeros_left * ones_right
            impostor_pairs_total += n_left * n_right

    if impostor_pairs_total > 0:
        impostor_diff_rate = impostor_mismatch / float(impostor_pairs_total)
    else:
        impostor_diff_rate = np.full(dim, np.nan, dtype=np.float64)

    genuine_stability = 1.0 - genuine_flip_rate
    quality_gap = impostor_diff_rate - genuine_flip_rate
    rows: list[dict[str, Any]] = []
    for bit_index in range(dim):
        rows.append(
            {
                "split": str(split),
                "bit_index": int(bit_index),
                "bit_mean": float(bit_mean[bit_index]),
                "bit_balance_error": float(bit_balance_error[bit_index]),
                "near_zero_ratio_010": float(near_zero_ratio_010[bit_index]),
                "abs_confidence_mean": float(abs_confidence_mean[bit_index]),
                "genuine_flip_rate": float(genuine_flip_rate[bit_index]),
                "genuine_stability": float(genuine_stability[bit_index]),
                "impostor_diff_rate": float(impostor_diff_rate[bit_index]),
                "quality_gap": float(quality_gap[bit_index]),
            }
        )
    arrays = {
        "bit_mean": bit_mean,
        "bit_balance_error": bit_balance_error,
        "near_zero_ratio_010": near_zero_ratio_010,
        "abs_confidence_mean": abs_confidence_mean,
        "genuine_flip_rate": genuine_flip_rate,
        "genuine_stability": genuine_stability,
        "impostor_diff_rate": impostor_diff_rate,
        "quality_gap": quality_gap,
    }
    meta = {
        "num_genuine_pairs": int(genuine_pairs_total),
        "num_impostor_pairs": int(impostor_pairs_total),
    }
    return rows, arrays, meta
