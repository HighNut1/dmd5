"""Dynamic mask update helper for v2."""

def top_g_indices(scores, g=768):
    import numpy as np
    return np.argsort(-np.asarray(scores))[:int(g)]
