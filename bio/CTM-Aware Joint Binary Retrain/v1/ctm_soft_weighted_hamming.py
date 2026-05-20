from __future__ import annotations
import numpy as np

def weighted_hamming(bits, pair_a, pair_b, weights):
    bits = np.asarray(bits)
    weights = np.asarray(weights, dtype=np.float64)
    active = weights > 0
    denom = float(np.sum(weights[active])) + 1e-8
    return np.sum((bits[pair_a][:, active] != bits[pair_b][:, active]) * weights[active][None, :], axis=1) / denom
