from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a, b, dim=1)


def identity_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, labels.long())


def same_key_loss(c1: torch.Tensor, c2: torch.Tensor) -> torch.Tensor:
    return cosine_distance(c1, c2).mean()


def impostor_triplet_loss(c_anchor: torch.Tensor, c_positive: torch.Tensor, c_negative: torch.Tensor, margin: float) -> torch.Tensor:
    pos = cosine_distance(c_anchor, c_positive)
    neg = cosine_distance(c_anchor, c_negative)
    return F.relu(pos - neg + float(margin)).mean()


def diff_key_loss(c_base: torch.Tensor, c_diff_key: torch.Tensor, margin: float) -> torch.Tensor:
    dist = cosine_distance(c_base, c_diff_key)
    return F.relu(float(margin) - dist).mean()


def key_sensitivity_loss(c_base: torch.Tensor, c_near_key: torch.Tensor, margin: float) -> torch.Tensor:
    dist = cosine_distance(c_base, c_near_key)
    return F.relu(float(margin) - dist).mean()


def ste_sign(values: torch.Tensor) -> torch.Tensor:
    hard = torch.where(values >= 0.0, torch.ones_like(values), -torch.ones_like(values))
    return values + (hard - values).detach()


def binary_hamming_ste(a_logits: torch.Tensor, b_logits: torch.Tensor) -> torch.Tensor:
    a = ste_sign(torch.tanh(a_logits))
    b = ste_sign(torch.tanh(b_logits))
    similarity = torch.mean(a * b, dim=1)
    return 0.5 * (1.0 - similarity)


def approx_lyapunov_loss(
    states_a: list[torch.Tensor],
    states_b: list[torch.Tensor],
    target: float = 0.02,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(states_a) != len(states_b):
        raise ValueError("state trajectories must have the same length")
    if len(states_a) < 2:
        zero = states_a[0].new_zeros(())
        return zero, zero.detach()

    stack_a = torch.stack(states_a, dim=1)
    stack_b = torch.stack(states_b, dim=1)
    deltas = torch.linalg.norm(stack_a - stack_b, dim=-1).clamp_min(eps)
    growth = torch.log(deltas[:, 1:] / deltas[:, :-1].clamp_min(eps)).mean()
    loss = F.relu(float(target) - growth)
    return loss, growth.detach()


def decorrelation_loss(codes: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if codes.ndim != 2:
        raise ValueError(f"expected 2D tensor, got shape={tuple(codes.shape)}")
    if codes.shape[0] < 2:
        return codes.new_zeros(())

    centered = codes - codes.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / float(max(codes.shape[0] - 1, 1))
    diag = torch.diag(cov).clamp_min(eps)
    inv_std = torch.rsqrt(diag)
    corr = cov * inv_std[:, None] * inv_std[None, :]
    identity = torch.eye(corr.shape[0], device=corr.device, dtype=corr.dtype)
    return torch.mean((corr - identity) ** 2)

