from __future__ import annotations

import torch


def high_conf_preserve_loss(
    z_new: torch.Tensor,
    z_ref: torch.Tensor,
    *,
    beta: float = 1.0,
    high_conf_threshold: float = 0.20,
) -> torch.Tensor:
    mask = torch.abs(z_ref) >= float(high_conf_threshold)
    if not torch.any(mask):
        return z_new.sum() * 0.0
    s_new = torch.tanh(float(beta) * z_new)
    s_ref = torch.tanh(float(beta) * z_ref)
    return torch.mean((s_new[mask] - s_ref[mask]) ** 2)
