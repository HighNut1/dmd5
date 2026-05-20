from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def zero_like_loss(reference: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), dtype=reference.dtype, device=reference.device)


def high_conf_soft_preserve_loss(
    z_new: torch.Tensor,
    z_ref: torch.Tensor | None,
    *,
    beta: float,
    high_conf_threshold: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if z_ref is None:
        return zero_like_loss(z_new), {"status": "reference_unavailable", "high_conf_fraction": 0.0}
    ref = z_ref.to(device=z_new.device, dtype=z_new.dtype)
    mask = torch.abs(ref) >= float(high_conf_threshold)
    if not torch.any(mask):
        return zero_like_loss(z_new), {"status": "no_high_conf_bits", "high_conf_fraction": 0.0}
    s_new = torch.tanh(float(beta) * z_new)
    s_ref = torch.tanh(float(beta) * ref)
    loss = torch.mean((s_new[mask] - s_ref[mask]) ** 2)
    return loss, {
        "status": "ok",
        "high_conf_fraction": float(mask.float().mean().detach().cpu().item()),
    }


def high_conf_sign_anchor_loss(
    z_new: torch.Tensor,
    z_ref: torch.Tensor | None,
    *,
    high_conf_threshold: float,
    anchor_margin: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if z_ref is None:
        return zero_like_loss(z_new), {"status": "reference_unavailable", "high_conf_fraction": 0.0}
    ref = z_ref.to(device=z_new.device, dtype=z_new.dtype)
    mask = torch.abs(ref) >= float(high_conf_threshold)
    if not torch.any(mask):
        return zero_like_loss(z_new), {"status": "no_high_conf_bits", "high_conf_fraction": 0.0}
    sign_ref = torch.where(ref >= 0.0, torch.ones_like(ref), -torch.ones_like(ref))
    loss = torch.mean(F.relu(float(anchor_margin) - z_new[mask] * sign_ref[mask]) ** 2)
    return loss, {
        "status": "ok",
        "high_conf_fraction": float(mask.float().mean().detach().cpu().item()),
    }
