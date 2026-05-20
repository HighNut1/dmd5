from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from metric_utils import LoadedEmbeddingSplit, hard_sign_binary


def _sample_keys(split: LoadedEmbeddingSplit) -> list[str]:
    user_ids = split.user_ids if split.user_ids is not None else np.asarray(["" for _ in range(split.num_samples)], dtype=object)
    paths = split.paths if split.paths is not None else np.asarray(["" for _ in range(split.num_samples)], dtype=object)
    order_ids = split.order_ids if split.order_ids is not None else np.arange(split.num_samples, dtype=np.int64)
    keys: list[str] = []
    for idx in range(split.num_samples):
        path_text = str(paths[idx])
        basename = Path(path_text).name if path_text else ""
        keys.append(f"{str(user_ids[idx])}::{int(order_ids[idx])}::{basename}")
    return keys


def align_split_embeddings(current_split: LoadedEmbeddingSplit, baseline_split: LoadedEmbeddingSplit) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if current_split.embeddings is None or baseline_split.embeddings is None:
        raise ValueError("current/baseline embeddings missing for drift computation")
    current_keys = _sample_keys(current_split)
    baseline_keys = _sample_keys(baseline_split)
    current_map = {key: idx for idx, key in enumerate(current_keys)}
    matched_base_indices: list[int] = []
    matched_cur_indices: list[int] = []
    matched_keys: list[str] = []
    for baseline_idx, key in enumerate(baseline_keys):
        current_idx = current_map.get(key)
        if current_idx is None:
            continue
        matched_base_indices.append(baseline_idx)
        matched_cur_indices.append(current_idx)
        matched_keys.append(key)
    if not matched_keys:
        raise ValueError("no matched samples between current and baseline splits")
    baseline = np.asarray(baseline_split.embeddings, dtype=np.float32)[matched_base_indices]
    current = np.asarray(current_split.embeddings, dtype=np.float32)[matched_cur_indices]
    return current, baseline, matched_keys


def compute_split_drift_metrics(
    *,
    group_name: str,
    checkpoint_tag: str,
    split_name: str,
    current_split: LoadedEmbeddingSplit,
    baseline_split: LoadedEmbeddingSplit,
) -> dict[str, Any]:
    current, baseline, matched_keys = align_split_embeddings(current_split, baseline_split)
    current_bits = hard_sign_binary(current)
    baseline_bits = hard_sign_binary(baseline)
    cosine = np.sum(current * baseline, axis=1) / (np.linalg.norm(current, axis=1) * np.linalg.norm(baseline, axis=1) + 1e-8)
    current_norm = np.linalg.norm(current, axis=1)
    baseline_norm = np.linalg.norm(baseline, axis=1)
    current_near_zero = float(np.mean(np.abs(current) <= 0.10))
    baseline_near_zero = float(np.mean(np.abs(baseline) <= 0.10))
    baseline_balance = np.mean(np.abs(np.mean(baseline_bits, axis=0) - 0.5))
    current_balance = np.mean(np.abs(np.mean(current_bits, axis=0) - 0.5))
    mask_010 = np.abs(baseline) >= 0.10
    mask_020 = np.abs(baseline) >= 0.20
    return {
        "group_name": str(group_name),
        "checkpoint_tag": str(checkpoint_tag),
        "split": str(split_name),
        "num_matched_samples": int(len(matched_keys)),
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
        "bit_balance_mean": float(current_balance),
        "bit_balance_delta_vs_R0": float(current_balance - baseline_balance),
    }

