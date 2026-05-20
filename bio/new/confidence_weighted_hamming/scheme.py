from __future__ import annotations

import numpy as np


def build_scheme(context):
    codes = context["test_codes"]
    conf_h = context["test_conf_h"].astype(np.float32, copy=False)

    def distance_fn(i: int, js: np.ndarray) -> np.ndarray:
        weights = np.minimum(conf_h[js], conf_h[i])
        mismatch = (codes[js] != codes[i]).astype(np.float32)
        return (mismatch * weights).sum(axis=1) / (weights.sum(axis=1) + 1e-6)

    return {
        "name": "confidence_weighted_hamming",
        "description": "对每对样本按 bit 置信度最小值加权，弱化临界 bit 的 mismatch 惩罚。",
        "distance_name": "confidence_weighted_hamming",
        "effective_bits": int(codes.shape[1]),
        "distance_fn": distance_fn,
    }
