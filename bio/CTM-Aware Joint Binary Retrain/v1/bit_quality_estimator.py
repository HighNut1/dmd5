from __future__ import annotations
import numpy as np

def quality_score(impostor_diff_rate, genuine_flip_rate, near_zero_ratio=None, balance_deviation=None):
    score = np.asarray(impostor_diff_rate) - np.asarray(genuine_flip_rate)
    if near_zero_ratio is not None:
        score = score - 0.5 * np.asarray(near_zero_ratio)
    if balance_deviation is not None:
        score = score - 0.2 * np.asarray(balance_deviation)
    return score
