from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class UserSplit:
    train_users: list[str]
    val_users: list[str]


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


class UserTripletBatchSampler:
    def __init__(
        self,
        user_ids: np.ndarray,
        *,
        allowed_users: list[str],
        batch_users: int = 16,
        samples_per_user: int = 4,
        num_batches: int | None = None,
        seed: int = 20260504,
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
        total_samples = int(sum(len(indices) for indices in self.indices_by_user.values()))
        default_batches = max(1, int(math.ceil(total_samples / float(max(1, self.batch_users * self.samples_per_user)))))
        self.num_batches = int(num_batches if num_batches is not None else default_batches)

    @property
    def num_users(self) -> int:
        return len(self.users)

    @property
    def num_samples(self) -> int:
        return int(sum(len(indices) for indices in self.indices_by_user.values()))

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
            active_users = sorted(selected_by_user.keys())
            for user_id in active_users:
                chosen = selected_by_user[user_id]
                other_users = [name for name in active_users if name != user_id]
                if chosen.size < 2 or not other_users:
                    continue
                for anchor in chosen.tolist():
                    pos_candidates = [int(item) for item in chosen.tolist() if int(item) != int(anchor)]
                    if not pos_candidates:
                        continue
                    pos_idx = int(rng.choice(np.asarray(pos_candidates, dtype=np.int64)))
                    neg_user = str(rng.choice(np.asarray(other_users, dtype=object)))
                    neg_idx = int(rng.choice(selected_by_user[neg_user]))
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

