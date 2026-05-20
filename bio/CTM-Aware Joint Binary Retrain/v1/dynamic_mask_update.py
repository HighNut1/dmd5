from __future__ import annotations
import numpy as np

def select_top_g_mask(scores, g=768):
    scores = np.asarray(scores, dtype=np.float64)
    g = min(int(g), scores.size)
    return np.argsort(scores)[-g:][::-1].astype(np.int64)
