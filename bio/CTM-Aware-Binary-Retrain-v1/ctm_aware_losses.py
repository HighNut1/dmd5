from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ctm_soft_hamming import pair_distance_summary


def zero_like_loss(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def prebinary_margin_loss(z: torch.Tensor, margin: float = 0.10) -> torch.Tensor:
    return torch.mean(F.relu(float(margin) - torch.abs(z)) ** 2)


def ctm_pair_losses(
    z: torch.Tensor,
    genuine_pairs: torch.Tensor,
    impostor_pairs: torch.Tensor,
    selected_indices: torch.Tensor,
    weights: torch.Tensor | None,
    *,
    beta: float = 1.0,
    m_imp: float = 0.45,
    m_gap: float = 0.10,
) -> dict[str, Any]:
    summary = pair_distance_summary(
        z,
        genuine_pairs,
        impostor_pairs,
        selected_indices,
        weights,
        beta=float(beta),
    )
    genuine_dist = summary["genuine_distances"]
    impostor_dist = summary["impostor_distances"]
    loss_genuine = genuine_dist.mean() if genuine_dist is not None and genuine_dist.numel() else zero_like_loss(z)
    loss_impostor = F.relu(float(m_imp) - impostor_dist).mean() if impostor_dist is not None and impostor_dist.numel() else zero_like_loss(z)
    if genuine_dist is not None and genuine_dist.numel() and impostor_dist is not None and impostor_dist.numel():
        loss_gap = F.relu(float(m_gap) + genuine_dist.mean() - impostor_dist.mean())
    else:
        loss_gap = zero_like_loss(z)
    return {
        "loss_ctm_genuine": loss_genuine,
        "loss_ctm_impostor": loss_impostor,
        "loss_ctm_gap": loss_gap,
        "ctm_genuine_soft_mean": summary["genuine_mean"],
        "ctm_impostor_soft_mean": summary["impostor_mean"],
        "ctm_soft_gap": summary["gap"],
    }
