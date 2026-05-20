from __future__ import annotations

import torch


def stability_loss(soft_binary: torch.Tensor, z_ref: torch.Tensor, beta: float, threshold: float = 0.20) -> torch.Tensor:
    ref = z_ref.to(device=soft_binary.device, dtype=soft_binary.dtype)
    mask = torch.abs(ref) >= float(threshold)
    if not mask.any():
        return soft_binary.sum() * 0.0
    target = torch.tanh(float(beta) * ref)
    return torch.mean((soft_binary[mask] - target[mask]) ** 2)
