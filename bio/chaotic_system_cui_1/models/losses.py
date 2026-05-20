from __future__ import annotations

import torch
import torch.nn.functional as F


def pairwise_cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a, b, dim=1)


def ste_sign(codes: torch.Tensor) -> torch.Tensor:
    hard = torch.where(codes >= 0.0, torch.ones_like(codes), -torch.ones_like(codes))
    return codes + (hard - codes).detach()


def pairwise_ste_hamming_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_bits = ste_sign(a)
    b_bits = ste_sign(b)
    similarity = torch.mean(a_bits * b_bits, dim=1)
    return 0.5 * (1.0 - similarity)


def triplet_margin_loss(distance_pos: torch.Tensor, distance_neg: torch.Tensor, margin: float) -> torch.Tensor:
    return F.relu(distance_pos - distance_neg + float(margin)).mean()


def hamming_margin_loss(distance: torch.Tensor, margin: float) -> torch.Tensor:
    return F.relu(float(margin) - distance).mean()


def quantization_loss(codes: torch.Tensor) -> torch.Tensor:
    return torch.mean((torch.abs(codes) - 1.0) ** 2)


def bit_balance_loss(codes: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.mean(codes, dim=0) ** 2)


def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    n, m = matrix.shape
    if n != m:
        raise ValueError(f"expected square matrix, got {matrix.shape}")
    return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def template_decorrelation_loss(codes: torch.Tensor) -> torch.Tensor:
    if codes.ndim != 2:
        raise ValueError(f"expected 2D tensor, got {tuple(codes.shape)}")
    centered = codes - codes.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    normalized = centered / std
    corr = normalized.T @ normalized / max(normalized.shape[0], 1)
    diag = torch.diagonal(corr)
    off_diag = _off_diagonal(corr)
    diag_loss = torch.mean((diag - 1.0) ** 2)
    off_diag_loss = torch.mean(off_diag ** 2)
    return diag_loss + off_diag_loss


def lyapunov_divergence_loss(
    states_a: list[torch.Tensor],
    states_b: list[torch.Tensor],
    target: float = 0.02,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(states_a) != len(states_b):
        raise ValueError("state trajectories must have the same length")
    if len(states_a) < 2:
        zero = states_a[0].new_zeros(())
        return zero, zero

    stack_a = torch.stack(states_a, dim=1)
    stack_b = torch.stack(states_b, dim=1)
    deltas = torch.linalg.norm(stack_a - stack_b, dim=-1).clamp_min(eps)
    growth = torch.log(deltas[:, 1:] / deltas[:, :-1])
    mean_growth = growth.mean()
    loss = F.relu(float(target) - mean_growth)
    return loss, mean_growth.detach()
