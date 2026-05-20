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


def percentile_summary(values: np.ndarray, percentiles: list[int | float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {f"p{int(p)}": math.nan for p in percentiles}
    return {f"p{int(p)}": float(np.percentile(arr, p)) for p in percentiles}


def compute_roc_eer_threshold(
    positive_distances: np.ndarray,
    negative_distances: np.ndarray,
) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}

    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32)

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
    best = None
    for threshold in thresholds.tolist():
        fpr = float(np.mean(negative <= threshold))
        fnr = float(np.mean(positive > threshold))
        gap = abs(fpr - fnr)
        if best is None or gap < best[0]:
            best = (gap, fpr, float(threshold))
    return {
        "eer": math.nan if best is None else float(best[1]),
        "auc": math.nan,
        "eer_threshold": math.nan if best is None else float(best[2]),
    }


def grouped_indices(split_data: LoadedEmbeddingSplit) -> OrderedDict[str, list[int]]:
    if split_data.user_ids is None:
        return OrderedDict()
    order_ids = split_data.order_ids if split_data.order_ids is not None else np.arange(split_data.num_samples, dtype=np.int64)
    paths = split_data.paths if split_data.paths is not None else np.asarray(["" for _ in range(split_data.num_samples)], dtype=object)
    grouped: dict[str, list[int]] = {}
    for idx, user_id in enumerate(split_data.user_ids.tolist()):
        grouped.setdefault(str(user_id), []).append(idx)
    ordered = OrderedDict()
    for user_id in sorted(grouped.keys()):
        ordered[user_id] = sorted(grouped[user_id], key=lambda idx: (int(order_ids[idx]), str(paths[idx]), int(idx)))
    return ordered


def enumerate_genuine_pairs(
    groups: OrderedDict[str, list[int]],
    max_pairs: int | None = None,
    seed: int = 20260504,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pairs: list[tuple[int, int]] = []
    for indices in groups.values():
        for left in range(len(indices)):
            for right in range(left + 1, len(indices)):
                pairs.append((indices[left], indices[right]))
    total = len(pairs)
    if max_pairs is not None and total > int(max_pairs):
        rng = np.random.default_rng(int(seed))
        keep = np.sort(rng.choice(total, size=int(max_pairs), replace=False))
        pairs = [pairs[idx] for idx in keep.tolist()]
        sampled = True
    else:
        sampled = False
    if not pairs:
        return (
            np.asarray([], dtype=np.int32),
            np.asarray([], dtype=np.int32),
            {"total_pairs_before_sampling": total, "num_pairs": 0, "sampled": sampled, "sampling_seed": seed if sampled else None},
        )
    pair_arr = np.asarray(pairs, dtype=np.int32)
    return (
        pair_arr[:, 0],
        pair_arr[:, 1],
        {
            "total_pairs_before_sampling": int(total),
            "num_pairs": int(pair_arr.shape[0]),
            "sampled": bool(sampled),
            "sampling_seed": int(seed) if sampled else None,
        },
    )


def enumerate_impostor_pairs(
    groups: OrderedDict[str, list[int]],
    max_pairs: int | None = None,
    seed: int = 20260504,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    group_items = list(groups.items())
    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    counts: list[int] = []
    total = 0
    for left in range(len(group_items)):
        _, left_indices = group_items[left]
        left_arr = np.asarray(left_indices, dtype=np.int32)
        for right in range(left + 1, len(group_items)):
            _, right_indices = group_items[right]
            right_arr = np.asarray(right_indices, dtype=np.int32)
            count = int(left_arr.size * right_arr.size)
            total += count
            blocks.append((left_arr, right_arr))
            counts.append(count)

    if total == 0:
        return (
            np.asarray([], dtype=np.int32),
            np.asarray([], dtype=np.int32),
            {"total_pairs_before_sampling": 0, "num_pairs": 0, "sampled": False, "sampling_seed": None},
        )

    def materialize_from_positions(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cum_counts = np.cumsum(np.asarray(counts, dtype=np.int64))
        block_ids = np.searchsorted(cum_counts, positions, side="right")
        prev = np.where(block_ids == 0, 0, cum_counts[block_ids - 1])
        local = positions - prev
        out_a = np.empty(positions.shape[0], dtype=np.int32)
        out_b = np.empty(positions.shape[0], dtype=np.int32)
        unique_block_ids = np.unique(block_ids)
        for block_id in unique_block_ids.tolist():
            mask = block_ids == block_id
            left_arr, right_arr = blocks[int(block_id)]
            width = right_arr.size
            local_values = local[mask]
            out_a[mask] = left_arr[(local_values // width).astype(np.int64)]
            out_b[mask] = right_arr[(local_values % width).astype(np.int64)]
        return out_a, out_b

    if max_pairs is not None and total > int(max_pairs):
        rng = np.random.default_rng(int(seed))
        positions = np.sort(rng.choice(total, size=int(max_pairs), replace=False).astype(np.int64))
        sampled = True
        pair_a, pair_b = materialize_from_positions(positions)
    else:
        sampled = False
        pair_a = np.empty(total, dtype=np.int32)
        pair_b = np.empty(total, dtype=np.int32)
        cursor = 0
        for left_arr, right_arr in blocks:
            count = int(left_arr.size * right_arr.size)
            pair_a[cursor : cursor + count] = np.repeat(left_arr, right_arr.size)
            pair_b[cursor : cursor + count] = np.tile(right_arr, left_arr.size)
            cursor += count

    return (
        pair_a,
        pair_b,
        {
            "total_pairs_before_sampling": int(total),
            "num_pairs": int(pair_a.shape[0]),
            "sampled": bool(sampled),
            "sampling_seed": int(seed) if sampled else None,
        },
    )


def build_all_pairs(
    split_data: LoadedEmbeddingSplit,
    *,
    max_impostor_pairs: int | None = None,
    max_genuine_pairs: int | None = None,
    seed: int = 20260504,
) -> dict[str, Any]:
    groups = grouped_indices(split_data)
    genuine_a, genuine_b, genuine_meta = enumerate_genuine_pairs(groups, max_pairs=max_genuine_pairs, seed=seed)
    impostor_a, impostor_b, impostor_meta = enumerate_impostor_pairs(groups, max_pairs=max_impostor_pairs, seed=seed)
    return {
        "protocol": "all_pairs",
        "groups": groups,
        "genuine": {"a": genuine_a, "b": genuine_b, "meta": genuine_meta},
        "impostor": {"a": impostor_a, "b": impostor_b, "meta": impostor_meta},
    }


def build_frozen_eval_pairs(split_data: LoadedEmbeddingSplit) -> dict[str, Any]:
    groups = grouped_indices(split_data)
    genuine_pairs: list[tuple[int, int]] = []
    impostor_pairs: list[tuple[int, int]] = []
    for target_user, indices in groups.items():
        if len(indices) < 2:
            continue
        enroll_idx = indices[0]
        for probe_idx in indices[1:]:
            genuine_pairs.append((enroll_idx, probe_idx))
        for attacker_user, attacker_indices in groups.items():
            if attacker_user == target_user or len(attacker_indices) < 2:
                continue
            for probe_idx in attacker_indices[1:]:
                impostor_pairs.append((enroll_idx, probe_idx))
    genuine_arr = np.asarray(genuine_pairs, dtype=np.int32) if genuine_pairs else np.empty((0, 2), dtype=np.int32)
    impostor_arr = np.asarray(impostor_pairs, dtype=np.int32) if impostor_pairs else np.empty((0, 2), dtype=np.int32)
    return {
        "protocol": "frozen_enrollment_probe",
        "groups": groups,
        "genuine": {
            "a": genuine_arr[:, 0] if genuine_arr.size else np.asarray([], dtype=np.int32),
            "b": genuine_arr[:, 1] if genuine_arr.size else np.asarray([], dtype=np.int32),
            "meta": {"total_pairs_before_sampling": int(genuine_arr.shape[0]), "num_pairs": int(genuine_arr.shape[0]), "sampled": False, "sampling_seed": None},
        },
        "impostor": {
            "a": impostor_arr[:, 0] if impostor_arr.size else np.asarray([], dtype=np.int32),
            "b": impostor_arr[:, 1] if impostor_arr.size else np.asarray([], dtype=np.int32),
            "meta": {"total_pairs_before_sampling": int(impostor_arr.shape[0]), "num_pairs": int(impostor_arr.shape[0]), "sampled": False, "sampling_seed": None},
        },
    }


def pairwise_binary_metrics(
    bits: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    batch_size: int = 4096,
) -> dict[str, Any]:
    num_pairs = int(pair_a.shape[0])
    dim = int(bits.shape[1]) if bits.ndim == 2 else 0
    distances = np.empty(num_pairs, dtype=np.float32)
    mismatch_count = np.zeros(dim, dtype=np.float64)
    for start in range(0, num_pairs, batch_size):
        end = min(num_pairs, start + batch_size)
        mismatch = bits[pair_a[start:end]] != bits[pair_b[start:end]]
        distances[start:end] = np.mean(mismatch, axis=1, dtype=np.float32)
        mismatch_count += np.sum(mismatch, axis=0, dtype=np.float64)
    mismatch_rate = np.zeros(dim, dtype=np.float64) if num_pairs == 0 else mismatch_count / float(num_pairs)
    return {"distances": distances, "mismatch_rate": mismatch_rate, "num_pairs": num_pairs}


def summarize_hard_binary_metrics(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray,
) -> dict[str, Any]:
    genuine = np.asarray(genuine_distances, dtype=np.float32)
    impostor = np.asarray(impostor_distances, dtype=np.float32)
    roc = compute_roc_eer_threshold(genuine, impostor)
    return {
        "genuine_mean": float(np.mean(genuine)) if genuine.size else math.nan,
        "genuine_std": float(np.std(genuine)) if genuine.size else math.nan,
        "genuine_p50": float(np.percentile(genuine, 50)) if genuine.size else math.nan,
        "genuine_p75": float(np.percentile(genuine, 75)) if genuine.size else math.nan,
        "genuine_p90": float(np.percentile(genuine, 90)) if genuine.size else math.nan,
        "genuine_p95": float(np.percentile(genuine, 95)) if genuine.size else math.nan,
        "genuine_p99": float(np.percentile(genuine, 99)) if genuine.size else math.nan,
        "impostor_mean": float(np.mean(impostor)) if impostor.size else math.nan,
        "impostor_std": float(np.std(impostor)) if impostor.size else math.nan,
        "impostor_p1": float(np.percentile(impostor, 1)) if impostor.size else math.nan,
        "impostor_p5": float(np.percentile(impostor, 5)) if impostor.size else math.nan,
        "impostor_p10": float(np.percentile(impostor, 10)) if impostor.size else math.nan,
        "impostor_p25": float(np.percentile(impostor, 25)) if impostor.size else math.nan,
        "impostor_p50": float(np.percentile(impostor, 50)) if impostor.size else math.nan,
        "gap": float(np.mean(impostor) - np.mean(genuine)) if genuine.size and impostor.size else math.nan,
        "overlap_proxy": float(np.percentile(genuine, 95) - np.percentile(impostor, 5)) if genuine.size and impostor.size else math.nan,
        "eer": roc["eer"],
        "auc": roc["auc"],
        "eer_threshold": roc["eer_threshold"],
        "num_genuine_pairs": int(genuine.size),
        "num_impostor_pairs": int(impostor.size),
    }
