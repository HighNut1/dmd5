from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np


def pearson_corr(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.size != b.size or a.size == 0:
        return math.nan
    if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def _sample_impostor_pairs(
    user_ids: np.ndarray,
    max_impostor_pairs: int,
    sample_seed: int,
) -> np.ndarray:
    n = int(user_ids.shape[0])
    if max_impostor_pairs <= 0 or n <= 1:
        return np.zeros((0, 2), dtype=np.int64)

    rng = np.random.default_rng(int(sample_seed))
    pairs: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(max_impostor_pairs * 20, 5000)
    while len(pairs) < max_impostor_pairs and attempts < max_attempts:
        left = int(rng.integers(0, n))
        right = int(rng.integers(0, n - 1))
        if right >= left:
            right += 1
        if str(user_ids[left]) == str(user_ids[right]):
            attempts += 1
            continue
        a, b = (left, right) if left < right else (right, left)
        pairs.add((a, b))
        attempts += 1
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(sorted(pairs), dtype=np.int64)


def _compute_genuine_flip_rates(
    binary: np.ndarray,
    grouped: dict[str, list[int]],
    max_pairs_per_user: int | None,
    sample_seed: int,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(int(sample_seed))
    dim = int(binary.shape[1])
    diff_sum = np.zeros(dim, dtype=np.float64)
    pair_count = 0

    for user_id in sorted(grouped):
        indices = np.asarray(grouped[user_id], dtype=np.int64)
        if indices.size < 2:
            continue
        all_pairs = list(combinations(indices.tolist(), 2))
        if max_pairs_per_user is not None and len(all_pairs) > int(max_pairs_per_user):
            chosen = rng.choice(len(all_pairs), size=int(max_pairs_per_user), replace=False)
            pairs = [all_pairs[int(i)] for i in np.sort(chosen)]
        else:
            pairs = all_pairs
        if not pairs:
            continue
        left = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
        right = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
        diff_sum += np.sum(binary[left] != binary[right], axis=0, dtype=np.float64)
        pair_count += int(left.size)

    if pair_count == 0:
        return np.zeros(dim, dtype=np.float64), 0
    return diff_sum / float(pair_count), int(pair_count)


def _compute_impostor_diff_rates(
    binary: np.ndarray,
    user_ids: np.ndarray,
    max_impostor_pairs: int,
    sample_seed: int,
    batch_size: int = 4096,
) -> tuple[np.ndarray, int]:
    pairs = _sample_impostor_pairs(user_ids, max_impostor_pairs=max_impostor_pairs, sample_seed=sample_seed)
    dim = int(binary.shape[1])
    if pairs.size == 0:
        return np.zeros(dim, dtype=np.float64), 0

    diff_sum = np.zeros(dim, dtype=np.float64)
    for start in range(0, int(pairs.shape[0]), int(batch_size)):
        batch = pairs[start : start + int(batch_size)]
        diff_sum += np.sum(binary[batch[:, 0]] != binary[batch[:, 1]], axis=0, dtype=np.float64)
    return diff_sum / float(pairs.shape[0]), int(pairs.shape[0])


def compute_bit_quality_profile(
    source: Any,
    dataset_name: str,
    max_genuine_pairs_per_user: int | None = None,
    max_impostor_pairs: int = 200000,
    sample_seed: int = 20260504,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    embeddings = np.asarray(source.embeddings, dtype=np.float32)
    binary = np.asarray(source.binary, dtype=np.uint8)
    confidence = np.abs(embeddings).astype(np.float32, copy=False)
    positive_ratio = np.mean(binary, axis=0).astype(np.float64, copy=False)
    binary_variance = (positive_ratio * (1.0 - positive_ratio)).astype(np.float64, copy=False)
    bit_balance_score = (1.0 - np.abs(positive_ratio - 0.5) * 2.0).astype(np.float64, copy=False)
    confidence_mean = np.mean(confidence, axis=0).astype(np.float64, copy=False)
    confidence_median = np.median(confidence, axis=0).astype(np.float64, copy=False)
    confidence_std = np.std(confidence, axis=0).astype(np.float64, copy=False)

    genuine_flip, genuine_pair_count = _compute_genuine_flip_rates(
        binary,
        grouped=source.grouped,
        max_pairs_per_user=max_genuine_pairs_per_user,
        sample_seed=sample_seed,
    )
    impostor_diff, impostor_pair_count = _compute_impostor_diff_rates(
        binary,
        user_ids=np.asarray([record.user_id for record in source.records], dtype=np.str_),
        max_impostor_pairs=max_impostor_pairs,
        sample_seed=sample_seed,
    )

    rows: list[dict[str, Any]] = []
    for bit_index in range(int(embeddings.shape[1])):
        flip = float(genuine_flip[bit_index])
        stability = float(1.0 - flip)
        diff = float(impostor_diff[bit_index])
        similarity = float(1.0 - diff)
        ratio = float(diff / max(flip, 1e-6))
        clipped_ratio = float(diff / max(flip, 0.01))
        rows.append(
            {
                "dataset_name": str(dataset_name),
                "bit_index": int(bit_index),
                f"{dataset_name}_confidence_mean": float(confidence_mean[bit_index]),
                f"{dataset_name}_confidence_median": float(confidence_median[bit_index]),
                f"{dataset_name}_confidence_std": float(confidence_std[bit_index]),
                f"{dataset_name}_positive_ratio": float(positive_ratio[bit_index]),
                f"{dataset_name}_bit_variance": float(binary_variance[bit_index]),
                f"{dataset_name}_bit_balance_score": float(bit_balance_score[bit_index]),
                f"{dataset_name}_genuine_flip_rate": flip,
                f"{dataset_name}_genuine_stability": stability,
                f"{dataset_name}_impostor_diff_rate": diff,
                f"{dataset_name}_impostor_similarity_rate": similarity,
                f"{dataset_name}_stable_discriminative_score_lambda0p5": float(diff - 0.5 * flip),
                f"{dataset_name}_stable_discriminative_score": float(diff - 1.0 * flip),
                f"{dataset_name}_stable_discriminative_score_lambda1p0": float(diff - 1.0 * flip),
                f"{dataset_name}_stable_discriminative_score_lambda2p0": float(diff - 2.0 * flip),
                f"{dataset_name}_stable_discriminative_score_lambda3p0": float(diff - 3.0 * flip),
                f"{dataset_name}_stable_discriminative_ratio": ratio,
                f"{dataset_name}_stable_discriminative_ratio_clipped": clipped_ratio,
            }
        )

    meta = {
        "dataset_name": str(dataset_name),
        "num_samples": int(embeddings.shape[0]),
        "num_users": int(len(source.grouped)),
        "genuine_pair_count": int(genuine_pair_count),
        "impostor_pair_count": int(impostor_pair_count),
        "max_genuine_pairs_per_user": None if max_genuine_pairs_per_user is None else int(max_genuine_pairs_per_user),
        "max_impostor_pairs": int(max_impostor_pairs),
        "sample_seed": int(sample_seed),
        "pair_sampling_strategy": "all_genuine_pairs + sampled_impostor_pairs",
    }
    return rows, meta


def merge_train_test_profiles(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    train_map = {int(row["bit_index"]): row for row in train_rows}
    test_map = {int(row["bit_index"]): row for row in test_rows}
    merged: list[dict[str, Any]] = []
    for bit_index in sorted(set(train_map) | set(test_map)):
        row = {"bit_index": int(bit_index)}
        row.update(train_map.get(bit_index, {}))
        row.update(test_map.get(bit_index, {}))
        row.pop("dataset_name", None)
        merged.append(row)
    return merged


def profile_arrays(profile_rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not profile_rows:
        return {}
    keys = [key for key in profile_rows[0].keys() if key != "bit_index"]
    output: dict[str, np.ndarray] = {
        "bit_index": np.asarray([int(row["bit_index"]) for row in profile_rows], dtype=np.float64)
    }
    for key in keys:
        output[key] = np.asarray([float(row.get(key, math.nan)) for row in profile_rows], dtype=np.float64)
    return output


def bit_index_correlations(profile_rows: list[dict[str, Any]]) -> dict[str, float]:
    arrays = profile_arrays(profile_rows)
    bit_index = arrays["bit_index"]
    targets = [
        "train_genuine_flip_rate",
        "test_genuine_flip_rate",
        "train_impostor_diff_rate",
        "test_impostor_diff_rate",
        "train_confidence_mean",
        "test_confidence_mean",
        "train_stable_discriminative_score",
        "test_stable_discriminative_score",
        "train_bit_balance_score",
        "test_bit_balance_score",
    ]
    return {f"corr(bit_index, {key})": pearson_corr(bit_index, arrays[key]) for key in targets}


def selected_frequency_correlations(
    selected_frequency: np.ndarray,
    profile_rows: list[dict[str, Any]],
) -> dict[str, float]:
    arrays = profile_arrays(profile_rows)
    freq = np.asarray(selected_frequency, dtype=np.float64)
    targets = [
        "bit_index",
        "train_genuine_flip_rate",
        "test_genuine_flip_rate",
        "train_impostor_diff_rate",
        "test_impostor_diff_rate",
        "train_confidence_mean",
        "test_confidence_mean",
        "train_stable_discriminative_score",
        "test_stable_discriminative_score",
        "train_bit_balance_score",
        "test_bit_balance_score",
    ]
    output: dict[str, float] = {}
    for key in targets:
        output[f"corr(selected_frequency, {key})"] = pearson_corr(freq, arrays[key])
    return output
