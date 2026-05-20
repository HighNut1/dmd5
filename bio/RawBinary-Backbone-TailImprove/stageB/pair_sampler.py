from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import numpy as np
from torch.utils.data import Sampler


class IdentityBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        labels: list[int],
        user_ids: list[str],
        *,
        users_per_batch: int,
        samples_per_user: int,
        num_batches: int,
        seed: int,
        hard_negative_pool: dict[str, list[str]] | None = None,
        hard_negative_prob: float = 0.0,
    ) -> None:
        self.labels = [int(item) for item in labels]
        self.user_ids = [str(item) for item in user_ids]
        self.users_per_batch = int(users_per_batch)
        self.samples_per_user = int(samples_per_user)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.hard_negative_pool = hard_negative_pool or {}
        self.hard_negative_prob = float(hard_negative_prob)
        self.epoch = 0
        user_to_indices: dict[str, list[int]] = defaultdict(list)
        for index, user_id in enumerate(self.user_ids):
            user_to_indices[str(user_id)].append(index)
        self.user_to_indices = {user_id: indices for user_id, indices in user_to_indices.items() if indices}
        self.users = sorted(self.user_to_indices.keys())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + 1009 * self.epoch)
        for _ in range(self.num_batches):
            chosen_users: list[str] = []
            if self.hard_negative_pool and rng.random() < self.hard_negative_prob:
                anchor_user = rng.choice(self.users)
                chosen_users.append(anchor_user)
                hard_users = [user for user in self.hard_negative_pool.get(anchor_user, []) if user in self.user_to_indices and user != anchor_user]
                rng.shuffle(hard_users)
                chosen_users.extend(hard_users[: max(0, self.users_per_batch - 1)])
            while len(chosen_users) < self.users_per_batch:
                candidate = rng.choice(self.users)
                if candidate not in chosen_users:
                    chosen_users.append(candidate)
            batch_indices: list[int] = []
            for user_id in chosen_users[: self.users_per_batch]:
                indices = list(self.user_to_indices[user_id])
                if len(indices) >= self.samples_per_user:
                    chosen = rng.sample(indices, self.samples_per_user)
                else:
                    chosen = [rng.choice(indices) for _ in range(self.samples_per_user)]
                batch_indices.extend(chosen)
            rng.shuffle(batch_indices)
            yield batch_indices

    def __len__(self) -> int:
        return self.num_batches


def build_batch_triplets(
    user_ids: list[str],
    *,
    hard_negative_pool: dict[str, list[str]] | None = None,
    hard_negative_enabled: bool = False,
    hard_negative_prob: float = 0.0,
    seed: int = 0,
) -> dict[str, Any]:
    rng = random.Random(int(seed))
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, user_id in enumerate(user_ids):
        grouped[str(user_id)].append(index)

    anchors: list[int] = []
    positives: list[int] = []
    negatives: list[int] = []
    hard_flags: list[int] = []
    positive_pairs = 0
    negative_pairs = 0
    label_order = sorted(grouped.keys())

    for user_id in label_order:
        indices = grouped[user_id]
        if len(indices) < 2:
            continue
        neg_indices_all = [index for other_user, other_indices in grouped.items() if other_user != user_id for index in other_indices]
        if not neg_indices_all:
            continue
        preferred_users = set((hard_negative_pool or {}).get(user_id, []))
        preferred_negatives = [index for other_user, other_indices in grouped.items() if other_user in preferred_users for index in other_indices]
        for left in range(len(indices)):
            for right in range(left + 1, len(indices)):
                anchor_idx = indices[left]
                pos_idx = indices[right]
                anchors.append(anchor_idx)
                positives.append(pos_idx)
                positive_pairs += 1
                use_hard = bool(hard_negative_enabled and preferred_negatives and rng.random() < float(hard_negative_prob))
                if use_hard:
                    neg_idx = rng.choice(preferred_negatives)
                    hard_flags.append(1)
                else:
                    neg_idx = rng.choice(neg_indices_all)
                    hard_flags.append(0)
                negatives.append(neg_idx)
                negative_pairs += 1

    return {
        "anchor": np.asarray(anchors, dtype=np.int64),
        "positive": np.asarray(positives, dtype=np.int64),
        "negative": np.asarray(negatives, dtype=np.int64),
        "hard_negative_flags": np.asarray(hard_flags, dtype=np.int64),
        "num_pairs": int(positive_pairs + negative_pairs),
        "num_triplets": int(len(anchors)),
        "num_positive_pairs": int(positive_pairs),
        "num_negative_pairs": int(negative_pairs),
        "num_users_seen": int(len(grouped)),
        "sampler_status": "ok" if anchors else "insufficient_pairs",
    }
