from __future__ import annotations
import numpy as np

def random_wrong_key_mask(dim=1024, g=768, seed=20260514):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(np.arange(dim), size=min(g, dim), replace=False)).astype(np.int64)
