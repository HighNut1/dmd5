from __future__ import annotations
from collections import defaultdict
import random

class IdentityBalancedSampler:
    def __init__(self, labels, identities_per_batch=16, samples_per_identity=4, seed=20260514):
        self.labels = [str(x) for x in labels]
        self.identities_per_batch = int(identities_per_batch)
        self.samples_per_identity = int(samples_per_identity)
        self.seed = int(seed)
        self.groups = defaultdict(list)
        for idx, label in enumerate(self.labels):
            self.groups[label].append(idx)

    def make_batch(self):
        rng = random.Random(self.seed)
        ids = [k for k, v in self.groups.items() if v]
        chosen = rng.sample(ids, min(self.identities_per_batch, len(ids)))
        batch = []
        for identity in chosen:
            vals = self.groups[identity]
            if len(vals) >= self.samples_per_identity:
                batch.extend(rng.sample(vals, self.samples_per_identity))
            else:
                batch.extend(rng.choices(vals, k=self.samples_per_identity))
        return batch
