from __future__ import annotations

from typing import Any

import torch

from ctm_soft_hamming_feature_head import pair_soft_hamming_distances, summarize_distances


def _all_batch_pairs(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(labels.shape[0])
    if n < 2:
        empty = torch.empty((0,), dtype=torch.long, device=labels.device)
        return empty, empty, torch.empty((0,), dtype=torch.bool, device=labels.device)
    rows, cols = torch.triu_indices(n, n, offset=1, device=labels.device)
    same = labels[rows] == labels[cols]
    return rows, cols, same


def sample_hard_pairs(
    labels: torch.Tensor,
    outputs: dict[str, torch.Tensor],
    selected_indices: torch.Tensor,
    weights: torch.Tensor,
    *,
    topk_genuine: int = 16,
    topk_impostor: int = 32,
    use_reliability: bool = True,
) -> dict[str, Any]:
    pair_a, pair_b, same = _all_batch_pairs(labels)
    genuine_a = pair_a[same]
    genuine_b = pair_b[same]
    impostor_a = pair_a[~same]
    impostor_b = pair_b[~same]
    genuine_d = pair_soft_hamming_distances(outputs, genuine_a, genuine_b, selected_indices, weights, use_reliability=use_reliability)
    impostor_d = pair_soft_hamming_distances(outputs, impostor_a, impostor_b, selected_indices, weights, use_reliability=use_reliability)

    if genuine_d.numel():
        k_g = min(int(topk_genuine), int(genuine_d.numel()))
        hard_g_values, hard_g_pos = torch.topk(genuine_d, k=k_g, largest=True)
        hard_genuine_a = genuine_a[hard_g_pos]
        hard_genuine_b = genuine_b[hard_g_pos]
    else:
        k_g = 0
        hard_g_values = genuine_d
        hard_genuine_a = genuine_a
        hard_genuine_b = genuine_b
    if impostor_d.numel():
        k_i = min(int(topk_impostor), int(impostor_d.numel()))
        hard_i_values, hard_i_pos = torch.topk(impostor_d, k=k_i, largest=False)
        hard_impostor_a = impostor_a[hard_i_pos]
        hard_impostor_b = impostor_b[hard_i_pos]
    else:
        k_i = 0
        hard_i_values = impostor_d
        hard_impostor_a = impostor_a
        hard_impostor_b = impostor_b

    stats = summarize_distances(genuine_d, impostor_d)
    stats.update(
        {
            "num_genuine_pairs": int(genuine_d.numel()),
            "num_impostor_pairs": int(impostor_d.numel()),
            "num_hard_genuine": int(k_g),
            "num_hard_impostor": int(k_i),
            "hard_genuine_mean": float(torch.mean(hard_g_values).detach().cpu().item()) if hard_g_values.numel() else float("nan"),
            "hard_impostor_mean": float(torch.mean(hard_i_values).detach().cpu().item()) if hard_i_values.numel() else float("nan"),
            "pair_loss_active": bool(genuine_d.numel() > 0 and impostor_d.numel() > 0),
            "pair_loss_active_ratio": 1.0 if genuine_d.numel() > 0 and impostor_d.numel() > 0 else 0.0,
        }
    )
    return {
        "genuine_a": genuine_a,
        "genuine_b": genuine_b,
        "impostor_a": impostor_a,
        "impostor_b": impostor_b,
        "hard_genuine_a": hard_genuine_a,
        "hard_genuine_b": hard_genuine_b,
        "hard_impostor_a": hard_impostor_a,
        "hard_impostor_b": hard_impostor_b,
        "genuine_distances": genuine_d,
        "impostor_distances": impostor_d,
        "hard_genuine_distances": hard_g_values,
        "hard_impostor_distances": hard_i_values,
        "stats": stats,
    }
