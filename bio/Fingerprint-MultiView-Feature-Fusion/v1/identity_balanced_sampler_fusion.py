from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
from torch.utils.data import Sampler


class IdentityBalancedBatchSampler(Sampler[list[int]]):
    def __init__(self, finger_ids, p: int = 8, k: int = 4, max_batches: int | None = None, seed: int = 20260515):
        self.finger_ids = np.asarray(finger_ids, dtype=object)
        self.p = int(p)
        self.k = int(k)
        self.max_batches = max_batches
        self.seed = int(seed)
        self.epoch = 0
        self.by_identity: dict[str, list[int]] = defaultdict(list)
        for idx, fid in enumerate(self.finger_ids.tolist()):
            self.by_identity[str(fid)].append(int(idx))
        self.identities = sorted([fid for fid, indices in self.by_identity.items() if len(indices) >= 2])
        self.p = min(self.p, max(1, len(self.identities)))
        batches_by_size = max(1, len(self.finger_ids) // max(1, self.p * self.k))
        self.num_batches = int(max_batches) if max_batches is not None else batches_by_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        ids = list(self.identities)
        if not ids:
            return
        for _ in range(self.num_batches):
            chosen = rng.sample(ids, k=min(self.p, len(ids)))
            batch: list[int] = []
            for fid in chosen:
                pool = self.by_identity[fid]
                if len(pool) >= self.k:
                    batch.extend(rng.sample(pool, k=self.k))
                else:
                    batch.extend(rng.choices(pool, k=self.k))
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return int(self.num_batches)

    def audit(self) -> dict:
        return {
            "identity_balanced_sampler_available": bool(self.identities),
            "num_identities": int(len(self.identities)),
            "p_identities": int(self.p),
            "images_per_identity": int(self.k),
            "batch_size": int(self.p * self.k),
            "num_batches": int(len(self)),
        }

