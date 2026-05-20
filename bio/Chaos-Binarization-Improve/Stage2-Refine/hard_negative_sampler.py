from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from metric_utils import enumerate_impostor_pairs, pairwise_binary_metrics


@dataclass
class UserSplit:
    train_users: list[str]
    val_users: list[str]


@dataclass
class HardNegativePool:
    topk_users_by_user: dict[str, list[str]]
    sampled_pair_a: np.ndarray
    sampled_pair_b: np.ndarray
    sampled_distances_before: np.ndarray
    selected_pair_mask: np.ndarray
    meta: dict[str, Any]


def split_train_val_users(user_ids: np.ndarray, val_ratio: float = 0.1, seed: int = 20260504) -> UserSplit:
    unique_users = sorted(set(map(str, np.asarray(user_ids).tolist())))
    rng = np.random.default_rng(int(seed))
    shuffled = unique_users.copy()
    rng.shuffle(shuffled)
    val_count = max(1, int(round(float(val_ratio) * len(shuffled)))) if len(shuffled) >= 10 else max(1, len(shuffled) // 5)
    val_users = sorted(shuffled[:val_count])
    train_users = sorted(user for user in shuffled if user not in set(val_users))
    if not train_users:
        train_users, val_users = val_users, []
    return UserSplit(train_users=train_users, val_users=val_users)


def _ordered_groups_from_user_ids(user_ids: np.ndarray) -> OrderedDict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, user_id in enumerate(np.asarray(user_ids).astype(str).tolist()):
        groups.setdefault(str(user_id), []).append(int(idx))
    ordered = OrderedDict()
    for user_id in sorted(groups.keys()):
        ordered[user_id] = groups[user_id]
    return ordered


def build_hard_negative_pool(
    user_ids: np.ndarray,
    hard_bits: np.ndarray,
    *,
    topk: int = 10,
    seed: int = 20260504,
    max_impostor_pairs: int = 200000,
) -> HardNegativePool:
    groups = _ordered_groups_from_user_ids(user_ids)
    pair_a, pair_b, meta = enumerate_impostor_pairs(groups, max_pairs=int(max_impostor_pairs), seed=int(seed))
    pair_metrics = pairwise_binary_metrics(np.asarray(hard_bits, dtype=np.uint8), pair_a, pair_b)
    distances = np.asarray(pair_metrics["distances"], dtype=np.float32)
    user_arr = np.asarray(user_ids).astype(str)

    relation_sum: dict[tuple[str, str], float] = {}
    relation_count: dict[tuple[str, str], int] = {}
    for idx in range(int(pair_a.shape[0])):
        ua = str(user_arr[int(pair_a[idx])])
        ub = str(user_arr[int(pair_b[idx])])
        if ua == ub:
            continue
        key = (ua, ub) if ua < ub else (ub, ua)
        relation_sum[key] = relation_sum.get(key, 0.0) + float(distances[idx])
        relation_count[key] = relation_count.get(key, 0) + 1

    relation_mean = {key: float(relation_sum[key] / max(1, relation_count[key])) for key in relation_sum}
    candidate_map: dict[str, list[tuple[str, float]]] = {user_id: [] for user_id in groups}
    for (ua, ub), mean_distance in relation_mean.items():
        candidate_map[ua].append((ub, float(mean_distance)))
        candidate_map[ub].append((ua, float(mean_distance)))

    topk_users_by_user: dict[str, list[str]] = {}
    selected_relation_scores: list[float] = []
    for user_id, candidates in candidate_map.items():
        ranked = sorted(candidates, key=lambda item: (float(item[1]), str(item[0])))
        chosen = [str(item[0]) for item in ranked[: int(topk)]]
        topk_users_by_user[str(user_id)] = chosen
        selected_relation_scores.extend([float(item[1]) for item in ranked[: int(topk)]])

    selected_mask = np.zeros(pair_a.shape[0], dtype=bool)
    for idx in range(int(pair_a.shape[0])):
        ua = str(user_arr[int(pair_a[idx])])
        ub = str(user_arr[int(pair_b[idx])])
        if ub in topk_users_by_user.get(ua, []) or ua in topk_users_by_user.get(ub, []):
            selected_mask[idx] = True

    score_arr = np.asarray(selected_relation_scores, dtype=np.float64) if selected_relation_scores else np.asarray([], dtype=np.float64)
    meta_out = {
        "topk": int(topk),
        "seed": int(seed),
        "sampled_impostor_pairs": int(pair_a.shape[0]),
        "impostor_sampling_meta": meta,
        "num_users": int(len(groups)),
        "num_hard_negative_users_per_user": float(np.mean([len(items) for items in topk_users_by_user.values()])) if topk_users_by_user else 0.0,
        "pool_distance_mean": float(np.mean(score_arr)) if score_arr.size else math.nan,
        "pool_distance_min": float(np.min(score_arr)) if score_arr.size else math.nan,
        "pool_distance_max": float(np.max(score_arr)) if score_arr.size else math.nan,
    }
    return HardNegativePool(
        topk_users_by_user=topk_users_by_user,
        sampled_pair_a=pair_a,
        sampled_pair_b=pair_b,
        sampled_distances_before=distances,
        selected_pair_mask=selected_mask,
        meta=meta_out,
    )


def summarize_hard_negative_shift(
    pool: HardNegativePool,
    train_bits_after: np.ndarray,
) -> dict[str, float]:
    after_metrics = pairwise_binary_metrics(np.asarray(train_bits_after, dtype=np.uint8), pool.sampled_pair_a, pool.sampled_pair_b)
    after_distances = np.asarray(after_metrics["distances"], dtype=np.float32)
    before = np.asarray(pool.sampled_distances_before, dtype=np.float32)[pool.selected_pair_mask]
    after = after_distances[pool.selected_pair_mask]
    return {
        "train_hard_negative_distance_mean_before": float(np.mean(before)) if before.size else math.nan,
        "train_hard_negative_distance_mean_after": float(np.mean(after)) if after.size else math.nan,
        "train_hard_negative_distance_p5_before": float(np.percentile(before, 5)) if before.size else math.nan,
        "train_hard_negative_distance_p5_after": float(np.percentile(after, 5)) if after.size else math.nan,
    }


class HardNegativeTripletBatchSampler:
    def __init__(
        self,
        user_ids: np.ndarray,
        *,
        allowed_users: list[str],
        batch_users: int = 16,
        samples_per_user: int = 4,
        num_batches: int | None = None,
        seed: int = 20260504,
        hard_negative: bool = False,
        hard_negative_pool: HardNegativePool | None = None,
        hard_negative_prob: float = 0.5,
    ) -> None:
        all_user_ids = np.asarray(user_ids).astype(str)
        allowed = set(map(str, allowed_users))
        self.indices_by_user: dict[str, np.ndarray] = {}
        for idx, user_id in enumerate(all_user_ids.tolist()):
            if user_id not in allowed:
                continue
            self.indices_by_user.setdefault(user_id, []).append(idx)
        self.indices_by_user = {
            user_id: np.asarray(indices, dtype=np.int64)
            for user_id, indices in sorted(self.indices_by_user.items())
            if len(indices) >= 2
        }
        self.users = sorted(self.indices_by_user.keys())
        self.batch_users = int(batch_users)
        self.samples_per_user = int(samples_per_user)
        self.seed = int(seed)
        self.hard_negative = bool(hard_negative)
        self.hard_negative_pool = hard_negative_pool
        self.hard_negative_prob = float(hard_negative_prob)
        total_samples = int(sum(len(indices) for indices in self.indices_by_user.values()))
        default_batches = max(1, int(math.ceil(total_samples / float(max(1, self.batch_users * self.samples_per_user)))))
        self.num_batches = int(num_batches if num_batches is not None else default_batches)

    @property
    def num_users(self) -> int:
        return len(self.users)

    @property
    def num_samples(self) -> int:
        return int(sum(len(indices) for indices in self.indices_by_user.values()))

    def _choose_negative_user(self, anchor_user: str, rng: np.random.Generator) -> str | None:
        all_others = [user_id for user_id in self.users if user_id != anchor_user]
        if not all_others:
            return None
        if self.hard_negative and self.hard_negative_pool is not None:
            hard_users = [
                user_id
                for user_id in self.hard_negative_pool.topk_users_by_user.get(anchor_user, [])
                if user_id in self.indices_by_user and user_id != anchor_user
            ]
            if hard_users and float(rng.random()) < self.hard_negative_prob:
                return str(rng.choice(np.asarray(hard_users, dtype=object)))
        return str(rng.choice(np.asarray(all_others, dtype=object)))

    def sample_epoch(self, epoch: int) -> tuple[list[dict[str, np.ndarray]], int]:
        if not self.users:
            return [], 0
        rng = np.random.default_rng(self.seed + int(epoch) * 1009)
        batches: list[dict[str, np.ndarray]] = []
        triplets_total = 0
        attempts = 0
        max_attempts = max(10, self.num_batches * 10)

        while len(batches) < self.num_batches and attempts < max_attempts:
            attempts += 1
            replace_users = len(self.users) < self.batch_users
            chosen_users = rng.choice(
                np.asarray(self.users, dtype=object),
                size=min(self.batch_users, len(self.users)) if not replace_users else self.batch_users,
                replace=replace_users,
            ).tolist()
            unique_users: list[str] = []
            seen: set[str] = set()
            for user_id in chosen_users:
                user_str = str(user_id)
                if user_str not in seen:
                    seen.add(user_str)
                    unique_users.append(user_str)

            selected_by_user: dict[str, np.ndarray] = {}
            for user_id in unique_users:
                indices = self.indices_by_user[user_id]
                count = min(self.samples_per_user, int(indices.size))
                selected = rng.choice(indices, size=count, replace=False)
                if selected.size >= 2:
                    selected_by_user[user_id] = np.asarray(selected, dtype=np.int64)
            if len(selected_by_user) < 2:
                continue

            anchors: list[int] = []
            positives: list[int] = []
            negatives: list[int] = []
            for user_id in sorted(selected_by_user.keys()):
                chosen = selected_by_user[user_id]
                if chosen.size < 2:
                    continue
                for anchor in chosen.tolist():
                    pos_candidates = [int(item) for item in chosen.tolist() if int(item) != int(anchor)]
                    if not pos_candidates:
                        continue
                    neg_user = self._choose_negative_user(str(user_id), rng)
                    if neg_user is None:
                        continue
                    pos_idx = int(rng.choice(np.asarray(pos_candidates, dtype=np.int64)))
                    neg_idx = int(rng.choice(self.indices_by_user[neg_user]))
                    anchors.append(int(anchor))
                    positives.append(pos_idx)
                    negatives.append(neg_idx)
            if not anchors:
                continue

            batch = {
                "anchor": np.asarray(anchors, dtype=np.int64),
                "positive": np.asarray(positives, dtype=np.int64),
                "negative": np.asarray(negatives, dtype=np.int64),
            }
            triplets_total += int(batch["anchor"].size)
            batches.append(batch)

        return batches, int(triplets_total)

