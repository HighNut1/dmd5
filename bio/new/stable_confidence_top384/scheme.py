from __future__ import annotations

import numpy as np


TOP_K = 384


def build_scheme(context):
    codes = context["test_codes"]
    conf_h = context["test_conf_h"].astype(np.float32, copy=False)
    bit_score = context["train_bit_score"].astype(np.float32, copy=False)

    def distance_fn(i: int, js: np.ndarray) -> np.ndarray:
        weights = np.minimum(conf_h[js], conf_h[i]) * bit_score[None, :]
        mismatch = (codes[js] != codes[i]).astype(np.float32)
        distances = np.empty(len(js), dtype=np.float32)

        for row_idx, (row_weights, row_mismatch) in enumerate(zip(weights, mismatch)):
            selected_idx = np.argpartition(row_weights, -TOP_K)[-TOP_K:]
            selected_weights = row_weights[selected_idx]
            selected_mismatch = row_mismatch[selected_idx]
            distances[row_idx] = float(
                (selected_mismatch * selected_weights).sum()
                / (selected_weights.sum() + 1e-6)
            )

        return distances

    return {
        "name": "stable_confidence_top384",
        "description": "每对样本只比较稳定度分数和置信度乘积最高的 384 个 bit，形成 top-k 置信度裁剪汉明距离。",
        "distance_name": "stability_confidence_topk_hamming",
        "effective_bits": TOP_K,
        "distance_fn": distance_fn,
    }
