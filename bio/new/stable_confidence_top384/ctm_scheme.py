from __future__ import annotations

import numpy as np


KEEP_RATIO = 384.0 / 1024.0


def build_ctm_scheme(context):
    def match_bits_fn(g: int) -> int:
        return max(1, int(round(g * KEEP_RATIO)))

    def prepare_template(
        code: np.ndarray,
        confidence: np.ndarray,
        bit_score: np.ndarray,
        key_indices: np.ndarray,
        g: int,
    ) -> dict[str, np.ndarray]:
        selected_bits = code[key_indices].astype(np.uint8, copy=False)
        selected_conf = confidence[key_indices].astype(np.float32, copy=False)
        selected_score = bit_score[key_indices].astype(np.float32, copy=False)

        # 固定 G 位模板先构建，再按全局 bit 稳定度分数做可靠性排序。
        order = np.argsort(-selected_score, kind="stable")
        return {
            "bits": selected_bits[order],
            "confidence": selected_conf[order],
            "score": selected_score[order],
        }

    def distance_fn(
        enroll_template: dict[str, np.ndarray],
        probe_template: dict[str, np.ndarray],
        g: int,
    ) -> float:
        keep_bits = match_bits_fn(g)
        enroll_bits = enroll_template["bits"][:keep_bits]
        probe_bits = probe_template["bits"][:keep_bits]
        enroll_conf = enroll_template["confidence"][:keep_bits]
        probe_conf = probe_template["confidence"][:keep_bits]
        enroll_score = enroll_template["score"][:keep_bits]
        probe_score = probe_template["score"][:keep_bits]

        mismatch = (enroll_bits != probe_bits).astype(np.float32)
        weights = np.minimum(enroll_conf, probe_conf) * np.minimum(enroll_score, probe_score)
        return float((mismatch * weights).sum() / (weights.sum() + 1e-6))

    return {
        "name": "stable_confidence_top384_ctm",
        "description": "固定 G 位 CTM 模板先按稳定度排序，再仅使用前 37.5% 最可靠 bit 做加权匹配。",
        "prepare_template": prepare_template,
        "distance_fn": distance_fn,
        "match_bits_fn": match_bits_fn,
    }
