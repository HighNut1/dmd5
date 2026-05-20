from __future__ import annotations

from typing import Any

import numpy as np

from bio.chaotic_system_3.chaos.permutation import build_chaos_permutation
from bio.chaotic_system_3.data.protocol import EmbeddingRecord
from bio.chaotic_system_3.protection.dual_threshold import (
    dual_threshold_binarize,
    estimate_deltas,
    estimate_thresholds,
)


def records_to_matrix(records: list[EmbeddingRecord], use_normalized_embedding: bool = True) -> np.ndarray:
    key = "norm_embedding" if use_normalized_embedding else "embedding"
    return np.stack(
        [
            np.asarray(getattr(record, key), dtype=np.float32)
            for record in records
        ]
    ).astype(np.float32, copy=False)


def _build_majority_codes(codes: np.ndarray, user_indices: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    num_users = len(user_indices)
    num_dims = codes.shape[1]
    prototypes = np.zeros((num_users, num_dims), dtype=np.int8)
    user_flip_rates = np.ones((num_users, num_dims), dtype=np.float32)

    for user_idx, indices in enumerate(user_indices):
        user_codes = codes[indices]
        pos = np.sum(user_codes > 0, axis=0)
        neg = np.sum(user_codes < 0, axis=0)
        majority = np.zeros(num_dims, dtype=np.int8)
        majority[pos > neg] = 1
        majority[neg > pos] = -1
        prototypes[user_idx] = majority

        valid = user_codes != 0
        valid_count = np.sum(valid, axis=0)
        mismatch = (user_codes != majority.reshape(1, -1)) & valid
        flip_rate = np.ones(num_dims, dtype=np.float32)
        nonzero_dims = valid_count > 0
        flip_rate[nonzero_dims] = np.sum(mismatch, axis=0)[nonzero_dims] / valid_count[nonzero_dims]
        user_flip_rates[user_idx] = flip_rate.astype(np.float32, copy=False)

    return prototypes, user_flip_rates


def compute_reliability_scores(
    records: list[EmbeddingRecord],
    tau: np.ndarray | None = None,
    delta: np.ndarray | None = None,
    delta_scale: float = 0.25,
    threshold_stat: str = "median",
    use_normalized_embedding: bool = True,
    intra_weight: float = 0.50,
    inter_weight: float = 0.35,
    balance_weight: float = 0.15,
) -> dict[str, Any]:
    if not records:
        raise ValueError("records must not be empty")

    vectors = records_to_matrix(records, use_normalized_embedding=use_normalized_embedding)
    tau = estimate_thresholds(vectors, stat=threshold_stat) if tau is None else np.asarray(tau, dtype=np.float32)
    delta = estimate_deltas(vectors, tau=tau, delta_scale=delta_scale) if delta is None else np.asarray(
        delta,
        dtype=np.float32,
    )
    codes = np.stack([dual_threshold_binarize(vector, tau=tau, delta=delta) for vector in vectors]).astype(
        np.int8,
        copy=False,
    )

    user_ids = np.asarray([record.user_id for record in records], dtype=np.str_)
    unique_user_ids = sorted(set(user_ids.tolist()))
    user_indices = [np.where(user_ids == user_id)[0] for user_id in unique_user_ids]

    prototypes, user_flip_rates = _build_majority_codes(codes, user_indices)

    certainty = np.mean(codes != 0, axis=0).astype(np.float32, copy=False)
    stability = (1.0 - np.mean(user_flip_rates, axis=0)).astype(np.float32, copy=False)

    balance = np.zeros(codes.shape[1], dtype=np.float32)
    positive = np.sum(codes > 0, axis=0).astype(np.float32)
    negative = np.sum(codes < 0, axis=0).astype(np.float32)
    nonzero = positive + negative
    valid_balance = nonzero > 0
    positive_ratio = np.zeros_like(balance)
    positive_ratio[valid_balance] = positive[valid_balance] / nonzero[valid_balance]
    balance[valid_balance] = 1.0 - np.abs(positive_ratio[valid_balance] - 0.5) / 0.5

    num_dims = codes.shape[1]
    inter_separation = np.zeros(num_dims, dtype=np.float32)
    prototypes = np.asarray(prototypes, dtype=np.int8)
    if len(prototypes) >= 2:
        pair_total = np.zeros(num_dims, dtype=np.float32)
        pair_diff = np.zeros(num_dims, dtype=np.float32)
        for left in range(len(prototypes)):
            for right in range(left + 1, len(prototypes)):
                valid = (prototypes[left] != 0) & (prototypes[right] != 0)
                pair_total += valid.astype(np.float32)
                pair_diff += ((prototypes[left] != prototypes[right]) & valid).astype(np.float32)
        valid_pairs = pair_total > 0
        inter_separation[valid_pairs] = pair_diff[valid_pairs] / pair_total[valid_pairs]

    weighted_core = (
        float(intra_weight) * stability
        + float(inter_weight) * inter_separation
        + float(balance_weight) * balance
    )
    scores = np.clip(weighted_core * certainty, 0.0, 1.0).astype(np.float32, copy=False)

    return {
        "scores": scores,
        "stability": stability,
        "inter_separation": inter_separation,
        "balance": balance,
        "certainty": certainty,
        "tau": tau.astype(np.float32, copy=False),
        "delta": delta.astype(np.float32, copy=False),
        "num_records": int(len(records)),
        "num_users": int(len(unique_user_ids)),
        "embedding_dim": int(vectors.shape[1]),
    }


def select_top_reliable_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    top_k = int(top_k)
    if top_k <= 0 or top_k >= len(scores):
        return np.arange(len(scores), dtype=np.int64)
    ranked = np.argsort(-scores, kind="mergesort")
    selected = np.sort(ranked[:top_k])
    return selected.astype(np.int64, copy=False)


def select_user_specific_subset(
    candidate_indices: np.ndarray,
    output_size: int,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 200,
    stream_id: str = "reliable_subset",
) -> np.ndarray:
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    output_size = int(output_size)
    if output_size <= 0 or output_size >= len(candidate_indices):
        return np.sort(candidate_indices).astype(np.int64, copy=False)

    permutation = build_chaos_permutation(
        length=len(candidate_indices),
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
        stream_id=stream_id,
    )
    chosen = candidate_indices[permutation[:output_size]]
    return np.sort(chosen).astype(np.int64, copy=False)


def summarize_reliability(reliability: dict[str, Any], top_k: int = 10) -> dict[str, Any]:
    scores = np.asarray(reliability["scores"], dtype=np.float32)
    stability = np.asarray(reliability["stability"], dtype=np.float32)
    inter_separation = np.asarray(reliability["inter_separation"], dtype=np.float32)
    balance = np.asarray(reliability["balance"], dtype=np.float32)
    certainty = np.asarray(reliability["certainty"], dtype=np.float32)
    top_indices = np.argsort(-scores, kind="mergesort")[: max(int(top_k), 0)]
    return {
        "num_records": int(reliability["num_records"]),
        "num_users": int(reliability["num_users"]),
        "embedding_dim": int(reliability["embedding_dim"]),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "stability_mean": float(np.mean(stability)),
        "stability_std": float(np.std(stability)),
        "inter_separation_mean": float(np.mean(inter_separation)),
        "inter_separation_std": float(np.std(inter_separation)),
        "balance_mean": float(np.mean(balance)),
        "balance_std": float(np.std(balance)),
        "certainty_mean": float(np.mean(certainty)),
        "certainty_std": float(np.std(certainty)),
        "top_indices": [int(index) for index in top_indices.tolist()],
        "top_scores": [float(scores[index]) for index in top_indices.tolist()],
    }
