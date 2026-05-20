from __future__ import annotations

import torch
import torch.nn.functional as F


def binary_approx_loss(block_soft: torch.Tensor) -> torch.Tensor:
    return torch.mean((torch.abs(block_soft) - 1.0) ** 2)


def bit_balance_loss(block_soft: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.mean(block_soft, dim=0) ** 2)


def block_same_triplet_losses(block_soft: torch.Tensor, labels: torch.Tensor, margin: float = 0.08) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, k = block_soft.shape
    if b < 3:
        zero = block_soft.sum() * 0.0
        return zero, zero
    dist = torch.mean(torch.abs(block_soft[:, None, :, :] - block_soft[None, :, :, :]) * 0.5, dim=-1)
    same = labels[:, None].eq(labels[None, :])
    eye = torch.eye(b, dtype=torch.bool, device=labels.device)
    pos_mask = same & ~eye
    neg_mask = ~same
    if not pos_mask.any() or not neg_mask.any():
        zero = block_soft.sum() * 0.0
        return zero, zero
    same_loss = dist[pos_mask].mean()
    pos_mean = torch.where(pos_mask[:, :, None], dist, torch.nan).nanmean(dim=1)
    neg_mean = torch.where(neg_mask[:, :, None], dist, torch.nan).nanmean(dim=1)
    valid = torch.isfinite(pos_mean) & torch.isfinite(neg_mean)
    trip = F.relu(float(margin) + pos_mean[valid] - neg_mean[valid]).mean() if valid.any() else block_soft.sum() * 0.0
    return same_loss, trip


def block_decorrelation_loss(block_soft: torch.Tensor) -> torch.Tensor:
    b, n, k = block_soft.shape
    if n <= 1:
        return block_soft.sum() * 0.0
    flat = block_soft.reshape(b, n, k)
    flat = flat - flat.mean(dim=0, keepdim=True)
    block_vec = flat.transpose(0, 1).reshape(n, b * k)
    block_vec = F.normalize(block_vec, p=2, dim=1)
    corr = block_vec @ block_vec.t()
    off = corr - torch.eye(n, device=block_soft.device)
    return torch.mean(off ** 2)


def reliability_proxy_loss(reliability: torch.Tensor, quality_target: torch.Tensor) -> torch.Tensor:
    q = reliability.float()
    target = quality_target.float().clamp(0.0, 1.0)
    mse = F.mse_loss(q, target)
    entropy = -(q * torch.log(q.clamp_min(1e-6)) + (1.0 - q) * torch.log((1.0 - q).clamp_min(1e-6))).mean()
    variance_floor = F.relu(0.02 - torch.var(q, unbiased=False))
    return mse - 0.01 * entropy + variance_floor

