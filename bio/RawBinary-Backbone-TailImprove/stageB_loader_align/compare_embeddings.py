from __future__ import annotations

from typing import Any

import numpy as np

from metric_utils import hard_sign_binary


def compute_embedding_drift(
    current_embeddings: np.ndarray,
    baseline_embeddings: np.ndarray,
    *,
    split: str,
) -> dict[str, Any]:
    current = np.asarray(current_embeddings, dtype=np.float32)
    baseline = np.asarray(baseline_embeddings, dtype=np.float32)
    if current.shape != baseline.shape:
        raise ValueError(f"shape mismatch for drift: current={current.shape}, baseline={baseline.shape}")
    current_bits = hard_sign_binary(current)
    baseline_bits = hard_sign_binary(baseline)
    cosine = np.sum(current * baseline, axis=1) / (np.linalg.norm(current, axis=1) * np.linalg.norm(baseline, axis=1) + 1e-8)
    current_norm = np.linalg.norm(current, axis=1)
    baseline_norm = np.linalg.norm(baseline, axis=1)
    current_near_zero = float(np.mean(np.abs(current) <= 0.10))
    baseline_near_zero = float(np.mean(np.abs(baseline) <= 0.10))
    mask_010 = np.abs(baseline) >= 0.10
    mask_020 = np.abs(baseline) >= 0.20
    return {
        "split": str(split),
        "num_matched_samples": int(current.shape[0]),
        "z_mse_vs_R0": float(np.mean((current - baseline) ** 2)),
        "z_mae_vs_R0": float(np.mean(np.abs(current - baseline))),
        "z_cosine_mean_vs_R0": float(np.mean(cosine)),
        "z_norm_ratio_vs_R0": float(np.mean(current_norm) / (np.mean(baseline_norm) + 1e-8)),
        "abs_z_mean_ratio_vs_R0": float(np.mean(np.abs(current)) / (np.mean(np.abs(baseline)) + 1e-8)),
        "z_std_ratio_vs_R0": float(np.std(current) / (np.std(baseline) + 1e-8)),
        "bit_flip_vs_R0": float(np.mean(current_bits != baseline_bits)),
        "high_conf_bit_flip_010_vs_R0": float(np.mean((current_bits != baseline_bits)[mask_010])) if np.any(mask_010) else 0.0,
        "high_conf_bit_flip_020_vs_R0": float(np.mean((current_bits != baseline_bits)[mask_020])) if np.any(mask_020) else 0.0,
        "near_zero_ratio_010": current_near_zero,
        "near_zero_ratio_delta_vs_R0": float(current_near_zero - baseline_near_zero),
    }
