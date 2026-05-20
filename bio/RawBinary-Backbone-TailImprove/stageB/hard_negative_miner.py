from __future__ import annotations

import itertools
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from metric_utils import grouped_indices, hard_sign_binary, load_embedding_npz


def build_hard_negative_pool(
    train_embedding_path: str | Path,
    *,
    topk: int = 10,
    samples_per_user_pair: int = 32,
    seed: int = 20260504,
) -> dict[str, Any]:
    split = load_embedding_npz(train_embedding_path, "train")
    if split.embeddings is None or split.user_ids is None:
        raise ValueError("baseline train embeddings could not be loaded for hard negative mining")
    bits = hard_sign_binary(split.embeddings)
    groups = grouped_indices(split)
    rng = random.Random(int(seed))
    user_scores: dict[tuple[str, str], dict[str, float]] = {}
    for left_user, right_user in itertools.combinations(groups.keys(), 2):
        left_indices = groups[left_user]
        right_indices = groups[right_user]
        all_pairs = [(a, b) for a in left_indices for b in right_indices]
        sample_count = min(len(all_pairs), int(samples_per_user_pair))
        chosen_pairs = rng.sample(all_pairs, sample_count) if len(all_pairs) > sample_count else all_pairs
        distances = [float(np.mean(bits[a] != bits[b])) for a, b in chosen_pairs]
        user_scores[(left_user, right_user)] = {
            "mean": float(np.mean(distances)),
            "p5": float(np.percentile(distances, 5)),
        }

    nearest_map: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (left_user, right_user), stats in user_scores.items():
        nearest_map[left_user].append((right_user, float(stats["mean"])))
        nearest_map[right_user].append((left_user, float(stats["mean"])))

    hard_pool = {
        user_id: [other for other, _ in sorted(rows, key=lambda item: item[1])[: int(topk)]]
        for user_id, rows in nearest_map.items()
    }

    selected_means: list[float] = []
    random_means: list[float] = []
    random_items = list(user_scores.values())
    for user_id, neighbors in hard_pool.items():
        _ = user_id
        for neighbor in neighbors:
            key = tuple(sorted((user_id, neighbor)))
            if key in user_scores:
                selected_means.append(float(user_scores[key]["mean"]))
    if random_items:
        sample_count = min(len(random_items), max(1, len(selected_means)))
        chosen_random = rng.sample(random_items, sample_count) if len(random_items) > sample_count else random_items
        random_means.extend([float(item["mean"]) for item in chosen_random])

    return {
        "pool": hard_pool,
        "num_users_with_hard_pool": int(len(hard_pool)),
        "topk": int(topk),
        "hard_negative_distance_mean": float(np.mean(selected_means)) if selected_means else None,
        "hard_negative_distance_p5": float(np.percentile(selected_means, 5)) if selected_means else None,
        "random_negative_distance_mean": float(np.mean(random_means)) if random_means else None,
        "random_negative_distance_p5": float(np.percentile(random_means, 5)) if random_means else None,
        "notes": "user-level hard negative pool built from sampled train all-pairs hard-binary distances",
    }


def hard_negative_report_row(group_name: str, hard_negative_enabled: bool, hard_negative_prob: float, pool_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "group_name": str(group_name),
        "hard_negative_enabled": bool(hard_negative_enabled),
        "topk": int(pool_summary["topk"]),
        "hard_negative_prob": float(hard_negative_prob),
        "num_users_with_hard_pool": int(pool_summary["num_users_with_hard_pool"]),
        "hard_negative_distance_mean": pool_summary["hard_negative_distance_mean"],
        "hard_negative_distance_p5": pool_summary["hard_negative_distance_p5"],
        "random_negative_distance_mean": pool_summary["random_negative_distance_mean"],
        "random_negative_distance_p5": pool_summary["random_negative_distance_p5"],
        "notes": pool_summary["notes"],
    }
