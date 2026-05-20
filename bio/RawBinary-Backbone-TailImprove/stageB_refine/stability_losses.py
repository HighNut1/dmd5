from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def soft_distance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.mean((left - right) ** 2, dim=1) / 4.0


def compute_stability_losses(
    student_z: torch.Tensor,
    teacher_z: torch.Tensor,
    student_soft_b: torch.Tensor,
    triplets: dict[str, Any],
    *,
    beta: float,
    high_conf_threshold: float,
    sign_margin: float,
    margin_rank: float,
    margin_imp: float,
) -> dict[str, torch.Tensor]:
    teacher_z = teacher_z.detach()
    loss_preserve = torch.mean((student_z - teacher_z) ** 2)
    loss_cos = torch.mean(1.0 - F.cosine_similarity(student_z, teacher_z, dim=1, eps=1e-8))

    high_conf_mask = (torch.abs(teacher_z) >= float(high_conf_threshold)).to(student_z.dtype)
    teacher_sign = torch.where(teacher_z >= 0.0, torch.ones_like(teacher_z), -torch.ones_like(teacher_z))
    sign_margin_term = F.relu(float(sign_margin) - student_z * teacher_sign) ** 2
    denom = torch.sum(high_conf_mask)
    if float(denom.item()) > 0.0:
        loss_sign = torch.sum(high_conf_mask * sign_margin_term) / denom
    else:
        loss_sign = torch.zeros((), device=student_z.device, dtype=student_z.dtype)

    abs_mean_gap = torch.mean(torch.abs(student_z)) - torch.mean(torch.abs(teacher_z))
    std_gap = torch.std(student_z) - torch.std(teacher_z)
    loss_scale = abs_mean_gap.pow(2) + std_gap.pow(2)

    anchor = triplets["anchor"]
    positive = triplets["positive"]
    negative = triplets["negative"]
    if int(anchor.size) == 0:
        zero = torch.zeros((), device=student_z.device, dtype=student_z.dtype)
        return {
            "loss_preserve": loss_preserve,
            "loss_cos": loss_cos,
            "loss_sign": loss_sign,
            "loss_scale": loss_scale,
            "loss_genuine": zero,
            "loss_rank": zero,
            "loss_imp": zero,
            "d_ap_mean": zero,
            "d_an_mean": zero,
        }

    anchor_index = torch.as_tensor(anchor, device=student_z.device, dtype=torch.long)
    positive_index = torch.as_tensor(positive, device=student_z.device, dtype=torch.long)
    negative_index = torch.as_tensor(negative, device=student_z.device, dtype=torch.long)
    d_ap = soft_distance(student_soft_b[anchor_index], student_soft_b[positive_index])
    d_an = soft_distance(student_soft_b[anchor_index], student_soft_b[negative_index])
    loss_genuine = torch.mean(d_ap)
    loss_rank = torch.mean(F.relu(d_ap - d_an + float(margin_rank)))
    loss_imp = torch.mean(F.relu(float(margin_imp) - d_an))
    return {
        "loss_preserve": loss_preserve,
        "loss_cos": loss_cos,
        "loss_sign": loss_sign,
        "loss_scale": loss_scale,
        "loss_genuine": loss_genuine,
        "loss_rank": loss_rank,
        "loss_imp": loss_imp,
        "d_ap_mean": torch.mean(d_ap),
        "d_an_mean": torch.mean(d_an),
    }

