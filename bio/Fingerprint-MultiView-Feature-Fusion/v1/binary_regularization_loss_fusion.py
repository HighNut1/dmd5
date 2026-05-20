from __future__ import annotations

import torch


def binary_loss(soft_binary: torch.Tensor) -> torch.Tensor:
    return torch.mean((torch.abs(soft_binary) - 1.0) ** 2)


def balance_loss(soft_binary: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.mean(soft_binary, dim=0) ** 2)

