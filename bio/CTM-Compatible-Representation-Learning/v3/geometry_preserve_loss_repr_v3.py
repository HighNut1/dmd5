from __future__ import annotations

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


def geometry_preserve_loss(soft_binary: torch.Tensor, z_ref: torch.Tensor, labels: torch.Tensor, beta: float, eps: float = 0.005) -> torch.Tensor:
    _, _, ii, ij = pair_indices(labels)
    if ii.numel() == 0:
        return soft_binary.sum() * 0.0
    ref_soft = torch.tanh(float(beta) * z_ref.to(device=soft_binary.device, dtype=soft_binary.dtype))
    d_ref = ((1.0 - ref_soft[ii] * ref_soft[ij]) / 2.0).mean(dim=1)
    d_new = ((1.0 - soft_binary[ii] * soft_binary[ij]) / 2.0).mean(dim=1)
    return F.relu(d_ref - d_new - float(eps)).mean()


def stability_loss(soft_binary: torch.Tensor, z_ref: torch.Tensor, beta: float, threshold: float = 0.20) -> torch.Tensor:
    ref = z_ref.to(device=soft_binary.device, dtype=soft_binary.dtype)
    mask = torch.abs(ref) >= float(threshold)
    if not mask.any():
        return soft_binary.sum() * 0.0
    target = torch.tanh(float(beta) * ref)
    return torch.mean((soft_binary[mask] - target[mask]) ** 2)
