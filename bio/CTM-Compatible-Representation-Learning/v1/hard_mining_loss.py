from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def pair_indices(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = labels.view(-1)
    same = labels[:, None].eq(labels[None, :])
    triu = torch.triu(torch.ones_like(same, dtype=torch.bool), diagonal=1)
    genuine = same & triu
    impostor = (~same) & triu
    gi, gj = genuine.nonzero(as_tuple=True)
    ii, ij = impostor.nonzero(as_tuple=True)
    return gi, gj, ii, ij


def cosine_distance_matrix(features: torch.Tensor) -> torch.Tensor:
    normed = F.normalize(features, dim=1)
    return (1.0 - torch.matmul(normed, normed.T)).clamp_min(0.0)


def hard_mining_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    topk_positive: int = 16,
    topk_negative: int = 32,
    margin: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float | int | bool]]:
    gi, gj, ii, ij = pair_indices(labels)
    if gi.numel() == 0 or ii.numel() == 0:
        zero = features.sum() * 0.0
        return zero, {
            "pair_loss_active": False,
            "num_genuine_pairs": int(gi.numel()),
            "num_impostor_pairs": int(ii.numel()),
            "hard_positive_mean": math.nan,
            "hard_negative_mean": math.nan,
        }
    dmat = cosine_distance_matrix(features)
    pos = dmat[gi, gj]
    neg = dmat[ii, ij]
    hard_pos = torch.topk(pos, k=min(int(topk_positive), pos.numel()), largest=True).values
    hard_neg = torch.topk(neg, k=min(int(topk_negative), neg.numel()), largest=False).values
    loss = F.relu(hard_pos.mean() - hard_neg.mean() + float(margin))
    return loss, {
        "pair_loss_active": True,
        "num_genuine_pairs": int(gi.numel()),
        "num_impostor_pairs": int(ii.numel()),
        "hard_positive_mean": float(hard_pos.detach().mean().cpu()),
        "hard_negative_mean": float(hard_neg.detach().mean().cpu()),
    }
