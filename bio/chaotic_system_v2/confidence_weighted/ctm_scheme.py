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
        "name": "chaos_confidence_weighted_hamming_ctm",
        "base_matcher": "confidence_weighted_hamming_ctm",
        "description": "与旧 confidence-weighted CTM 完全同 matcher，只把随机 key 换成 chaos key。",
        "prepare_template": prepare_template,
        "distance_fn": distance_fn,
        "match_bits_fn": lambda g: int(g),
    }
