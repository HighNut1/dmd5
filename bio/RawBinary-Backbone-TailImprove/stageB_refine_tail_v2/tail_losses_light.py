from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def soft_distance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.mean((left - right) ** 2, dim=1) / 4.0


def compute_tail_losses(
    student_soft_b: torch.Tensor,
    triplets: dict[str, Any],
    *,
    margin_rank: float,
    margin_imp: float,
) -> dict[str, torch.Tensor]:
    anchor = triplets["anchor"]
    positive = triplets["positive"]
    negative = triplets["negative"]
    if int(anchor.size) == 0:
        zero = torch.zeros((), device=student_soft_b.device, dtype=student_soft_b.dtype)
        return {
            "loss_genuine": zero,
            "loss_rank": zero,
            "loss_imp": zero,
            "d_ap_mean": zero,
            "d_an_mean": zero,
        }
    anchor_index = torch.as_tensor(anchor, device=student_soft_b.device, dtype=torch.long)
    positive_index = torch.as_tensor(positive, device=student_soft_b.device, dtype=torch.long)
    negative_index = torch.as_tensor(negative, device=student_soft_b.device, dtype=torch.long)
    d_ap = soft_distance(student_soft_b[anchor_index], student_soft_b[positive_index])
    d_an = soft_distance(student_soft_b[anchor_index], student_soft_b[negative_index])
    return {
        "loss_genuine": torch.mean(d_ap),
        "loss_rank": torch.mean(F.relu(d_ap - d_an + float(margin_rank))),
        "loss_imp": torch.mean(F.relu(float(margin_imp) - d_an)),
        "d_ap_mean": torch.mean(d_ap),
        "d_an_mean": torch.mean(d_an),
    }
