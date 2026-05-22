from __future__ import annotations

import numpy as np


def all_pairs(user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    users = np.asarray(user_ids).astype(str)
    left, right = np.triu_indices(int(users.size), k=1)
    labels = (users[left] == users[right]).astype(np.int8)
    pair_ids = [f"final_allpairs_{idx:08d}" for idx in range(int(left.size))]
    return left.astype(np.int64), right.astype(np.int64), labels, pair_ids
