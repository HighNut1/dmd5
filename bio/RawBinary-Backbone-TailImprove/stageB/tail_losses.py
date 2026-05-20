from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def soft_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mean((a - b) ** 2, dim=1) / 4.0


def zero_loss(device: torch.device) -> torch.Tensor:
    return torch.zeros((), device=device, dtype=torch.float32)


def compute_tail_losses(
    z: torch.Tensor,
    soft_b: torch.Tensor,
    triplet_pack: dict[str, Any],
    *,
    margin_rank: float,
    margin_imp: float,
    margin_q: float,
) -> dict[str, torch.Tensor]:
    device = z.device
    anchor = triplet_pack["anchor"]
    positive = triplet_pack["positive"]
    negative = triplet_pack["negative"]
    if int(anchor.size) == 0:
        return {
            "loss_genuine": zero_loss(device),
            "loss_imp": zero_loss(device),
            "loss_rank": zero_loss(device),
            "loss_near_zero": torch.mean(F.relu(float(margin_q) - torch.abs(z)) ** 2),
            "d_ap_mean": zero_loss(device),
            "d_an_mean": zero_loss(device),
        }

    anchor_idx = torch.as_tensor(anchor, dtype=torch.long, device=device)
    pos_idx = torch.as_tensor(positive, dtype=torch.long, device=device)
    neg_idx = torch.as_tensor(negative, dtype=torch.long, device=device)
    d_ap = soft_distance(soft_b[anchor_idx], soft_b[pos_idx])
    d_an = soft_distance(soft_b[anchor_idx], soft_b[neg_idx])
    loss_genuine = torch.mean(d_ap)
    loss_imp = torch.mean(F.relu(float(margin_imp) - d_an))
    loss_rank = torch.mean(F.relu(d_ap - d_an + float(margin_rank)))
    loss_near_zero = torch.mean(F.relu(float(margin_q) - torch.abs(z)) ** 2)
    return {
        "loss_genuine": loss_genuine,
        "loss_imp": loss_imp,
        "loss_rank": loss_rank,
        "loss_near_zero": loss_near_zero,
        "d_ap_mean": torch.mean(d_ap),
        "d_an_mean": torch.mean(d_an),
    }
