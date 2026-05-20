from __future__ import annotations

import numpy as np


def build_scheme(context):
    codes = context["test_codes"]
    conf_h = context["test_conf_h"].astype(np.float32, copy=False)
    bit_score = context["train_bit_score"].astype(np.float32, copy=False)

    def distance_fn(i: int, js: np.ndarray) -> np.ndarray:
        weights = np.minimum(conf_h[js], conf_h[i]) * bit_score[None, :]
        mismatch = (codes[js] != codes[i]).astype(np.float32)
        return (mismatch * weights).sum(axis=1) / (weights.sum(axis=1) + 1e-6)

    return {
        "name": "stable_confidence_hybrid",
        "description": "将训练集 bit 稳定度分数与测试时 pairwise 置信度相乘，得到稳定度感知的加权汉明距离。",
        "distance_name": "stability_confidence_weighted_hamming",
        "effective_bits": int(codes.shape[1]),
        "distance_fn": distance_fn,
    }
