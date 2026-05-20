from __future__ import annotations

import numpy as np


def build_ctm_scheme(context):
    def prepare_template(
        code: np.ndarray,
        confidence: np.ndarray,
        bit_score: np.ndarray,
        key_indices: np.ndarray,
        g: int,
    ) -> dict[str, np.ndarray]:
        return {
            "bits": code[key_indices].astype(np.uint8, copy=False),
            "confidence": confidence[key_indices].astype(np.float32, copy=False),
        }

    def distance_fn(
        enroll_template: dict[str, np.ndarray],
        probe_template: dict[str, np.ndarray],
        g: int,
    ) -> float:
        mismatch = (enroll_template["bits"] != probe_template["bits"]).astype(np.float32)
        weights = np.minimum(
            enroll_template["confidence"],
            probe_template["confidence"],
        )
        return float((mismatch * weights).sum() / (weights.sum() + 1e-6))

    return {
        "name": "confidence_weighted_hamming_ctm",
        "description": "CTM 模板匹配时引入 pairwise bit 置信度，对固定 G 位模板做加权汉明距离。",
        "prepare_template": prepare_template,
        "distance_fn": distance_fn,
        "match_bits_fn": lambda g: int(g),
    }
