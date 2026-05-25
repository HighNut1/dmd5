"""Domain generalization modules for RMDG."""

from __future__ import annotations

import torch
from torch import nn


class MixStyle(nn.Module):
    def __init__(self, p: float = 0.5, alpha: float = 0.1) -> None:
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(()) > self.p or x.size(0) < 2:
            return x
        mu = x.mean(dim=[2, 3], keepdim=True)
        sig = x.std(dim=[2, 3], keepdim=True) + 1e-6
        x_norm = (x - mu) / sig
        perm = torch.randperm(x.size(0), device=x.device)
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((x.size(0), 1, 1, 1)).to(x.device)
        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix


def coral_loss(z: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
    vals = []
    for d in domains.unique():
        part = z[domains == d]
        if part.size(0) > 2:
            part = part - part.mean(dim=0, keepdim=True)
            vals.append((part.T @ part) / max(part.size(0) - 1, 1))
    if len(vals) < 2:
        return z.new_tensor(0.0)
    return torch.mean((vals[0] - vals[1]) ** 2)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 0.1) -> torch.Tensor:
    return GradReverse.apply(x, lambd)

