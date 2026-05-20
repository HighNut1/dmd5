from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from tail_losses_light import compute_tail_losses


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
    _ = beta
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

    tail_losses = compute_tail_losses(
        student_soft_b,
        triplets,
        margin_rank=float(margin_rank),
        margin_imp=float(margin_imp),
    )
    return {
        "loss_preserve": loss_preserve,
        "loss_cos": loss_cos,
        "loss_sign": loss_sign,
        "loss_scale": loss_scale,
        "loss_genuine": tail_losses["loss_genuine"],
        "loss_rank": tail_losses["loss_rank"],
        "loss_imp": tail_losses["loss_imp"],
        "d_ap_mean": tail_losses["d_ap_mean"],
        "d_an_mean": tail_losses["d_an_mean"],
    }
