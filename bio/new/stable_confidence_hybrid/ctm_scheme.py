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
            "score": bit_score[key_indices].astype(np.float32, copy=False),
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
        ) * np.minimum(
            enroll_template["score"],
            probe_template["score"],
        )
        return float((mismatch * weights).sum() / (weights.sum() + 1e-6))

    return {
        "name": "stable_confidence_hybrid_ctm",
        "description": "固定 G 位 CTM 模板下，将训练 bit 稳定度与测试时置信度联合用于加权汉明匹配。",
        "prepare_template": prepare_template,
        "distance_fn": distance_fn,
        "match_bits_fn": lambda g: int(g),
    }
