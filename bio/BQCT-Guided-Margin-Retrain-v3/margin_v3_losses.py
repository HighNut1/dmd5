from __future__ import annotations

import torch
import torch.nn.functional as F


def zero_like_loss(reference: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), dtype=reference.dtype, device=reference.device)


def prebinary_margin_loss(z_prebinary: torch.Tensor, margin: float) -> torch.Tensor:
    z = torch.as_tensor(z_prebinary)
    return torch.mean(F.relu(float(margin) - torch.abs(z)) ** 2)


def decorrelation_loss(z_prebinary: torch.Tensor, beta: float) -> torch.Tensor:
    soft = torch.tanh(float(beta) * z_prebinary)
    centered = soft - torch.mean(soft, dim=0, keepdim=True)
    denom = torch.clamp(torch.std(centered, dim=0, unbiased=False, keepdim=True), min=1e-6)
    normalized = centered / denom
    corr = normalized.T @ normalized / max(1, int(normalized.shape[0]))
    offdiag = corr - torch.diag(torch.diag(corr))
    return torch.mean(offdiag ** 2)
