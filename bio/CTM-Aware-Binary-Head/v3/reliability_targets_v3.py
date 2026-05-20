from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from load_binary_head_v3_resources import safe_corr


def reliability_supervision_loss(reliability: torch.Tensor, q_target: torch.Tensor | None) -> torch.Tensor:
    if q_target is None:
        return reliability.sum() * 0.0
    target = q_target.to(device=reliability.device, dtype=reliability.dtype)
    return F.mse_loss(torch.mean(reliability, dim=0), target)


def reliability_metric_row(
    *,
    group_name: str,
    checkpoint_tag: str,
    batch_idx: int,
    reliability_mean_per_bit: np.ndarray,
    q_target: np.ndarray | None,
    ctm_weights: np.ndarray | None,
    selected_indices: np.ndarray | None,
    near_zero_ratio: np.ndarray | None = None,
) -> dict[str, Any]:
    rel = np.asarray(reliability_mean_per_bit, dtype=np.float64)
    selected = np.asarray(selected_indices if selected_indices is not None else [], dtype=np.int64)
    selected = selected[(selected >= 0) & (selected < rel.size)]
    q = np.asarray(q_target, dtype=np.float64) if q_target is not None else np.full(rel.shape, np.nan)
    weights = np.asarray(ctm_weights, dtype=np.float64) if ctm_weights is not None and np.asarray(ctm_weights).size == rel.size else np.full(rel.shape, np.nan)
    near_zero = (
        np.asarray(near_zero_ratio, dtype=np.float64)
        if near_zero_ratio is not None and np.asarray(near_zero_ratio).size == rel.size
        else np.full(rel.shape, np.nan)
    )
    return {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "batch_idx": int(batch_idx),
        "reliability_mean": float(np.nanmean(rel)) if rel.size else math.nan,
        "reliability_std": float(np.nanstd(rel)) if rel.size else math.nan,
        "reliability_selected_mean": float(np.nanmean(rel[selected])) if selected.size else math.nan,
        "reliability_quality_corr": safe_corr(rel, q),
        "reliability_ctm_weight_corr": safe_corr(rel, weights),
        "r_low_near_zero_corr": safe_corr(1.0 - rel, near_zero),
        "reliability_collapse_status": reliability_collapse_status(rel),
    }


def reliability_collapse_status(reliability_mean_per_bit: np.ndarray) -> str:
    rel = np.asarray(reliability_mean_per_bit, dtype=np.float64)
    if rel.size == 0:
        return "missing"
    mean = float(np.nanmean(rel))
    std = float(np.nanstd(rel))
    if mean < 0.05:
        return "collapsed_low"
    if mean > 0.95:
        return "collapsed_high"
    if std < 1e-4:
        return "collapsed_flat"
    return "ok"
