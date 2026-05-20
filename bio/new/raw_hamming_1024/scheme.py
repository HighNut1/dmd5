from __future__ import annotations

import numpy as np


def build_scheme(context):
    codes = context["test_codes"]

    def distance_fn(i: int, js: np.ndarray) -> np.ndarray:
        return np.mean(codes[js] != codes[i], axis=1).astype(np.float32)

    return {
        "name": "raw_hamming_1024",
        "description": "直接使用 local_expansion_v2 的原始 1024-bit 二值码，按标准归一化汉明距离评测。",
        "distance_name": "normalized_hamming",
        "effective_bits": int(codes.shape[1]),
        "distance_fn": distance_fn,
    }
