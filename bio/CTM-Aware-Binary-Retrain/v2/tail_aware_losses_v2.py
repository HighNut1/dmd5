from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ctm_soft_hamming_v2 import pair_distance_summary, tail_stat


def zero_like_loss(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def prebinary_margin_loss(z: torch.Tensor, margin: float = 0.10) -> torch.Tensor:
    return torch.mean(F.relu(float(margin) - torch.abs(z)) ** 2)


def hard_tail_pair_losses(
    z: torch.Tensor,
    pair_info: dict[str, Any],
    selected_indices: torch.Tensor,
    weights: torch.Tensor | None,
    *,
    beta: float = 1.0,
    m_imp: float = 0.45,
    m_gap: float = 0.10,
) -> dict[str, Any]:
    summary = pair_distance_summary(z, pair_info["genuine_pairs"], pair_info["impostor_pairs"], selected_indices, weights, beta=float(beta))
    genuine_dist = summary["genuine_distances"]
    impostor_dist = summary["impostor_distances"]
    hard_genuine = pair_info.get("hard_genuine_distances")
    hard_impostor = pair_info.get("hard_impostor_distances")
    loss_genuine = hard_genuine.mean() if hard_genuine is not None and hard_genuine.numel() else zero_like_loss(z)
    loss_impostor = F.relu(float(m_imp) - hard_impostor).mean() if hard_impostor is not None and hard_impostor.numel() else zero_like_loss(z)
    if genuine_dist is not None and genuine_dist.numel() and impostor_dist is not None and impostor_dist.numel():
        genuine_tail = tail_stat(genuine_dist, q=0.90, largest=True)
        impostor_tail = tail_stat(impostor_dist, q=0.10, largest=False)
        loss_tail = F.relu(float(m_gap) + genuine_tail - impostor_tail)
    else:
        genuine_tail = z.new_tensor(float("nan"))
        impostor_tail = z.new_tensor(float("nan"))
        loss_tail = zero_like_loss(z)
    return {
        "loss_hard_genuine": loss_genuine,
        "loss_hard_impostor": loss_impostor,
        "loss_tail_gap": loss_tail,
        "genuine_mean": summary["genuine_mean"],
        "impostor_mean": summary["impostor_mean"],
        "mean_gap": summary["gap"],
        "hard_genuine_mean": pair_info.get("hard_genuine_mean", z.new_tensor(float("nan"))),
        "hard_impostor_mean": pair_info.get("hard_impostor_mean", z.new_tensor(float("nan"))),
        "genuine_p90": genuine_tail,
        "impostor_p10": impostor_tail,
        "tail_gap": impostor_tail - genuine_tail if torch.isfinite(genuine_tail) and torch.isfinite(impostor_tail) else z.new_tensor(float("nan")),
    }


def ctm_pair_losses(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return hard_tail_pair_losses(*args, **kwargs)
