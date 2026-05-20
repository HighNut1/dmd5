from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def zero_like_loss(reference: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), dtype=reference.dtype, device=reference.device)


def prebinary_margin_loss(z_prebinary: torch.Tensor, margin: float) -> torch.Tensor:
    z = torch.as_tensor(z_prebinary)
    return torch.mean(F.relu(float(margin) - torch.abs(z)) ** 2)


def selected_margin_loss(
    z_prebinary: torch.Tensor,
    selected_indices: torch.Tensor | None,
    selected_margin: float,
) -> torch.Tensor:
    if selected_indices is None or int(selected_indices.numel()) == 0:
        return zero_like_loss(z_prebinary)
    z = z_prebinary.index_select(dim=1, index=selected_indices.to(z_prebinary.device))
    return torch.mean(F.relu(float(selected_margin) - torch.abs(z)) ** 2)


def _sample_pair_indices(pair_indices: torch.Tensor, *, max_pairs: int, seed: int) -> torch.Tensor:
    if int(pair_indices.shape[0]) <= int(max_pairs):
        return pair_indices
    generator = torch.Generator(device=pair_indices.device)
    generator.manual_seed(int(seed))
    keep = torch.randperm(int(pair_indices.shape[0]), device=pair_indices.device, generator=generator)[: int(max_pairs)]
    return pair_indices.index_select(0, keep)


def selected_quality_loss(
    z_prebinary: torch.Tensor,
    labels: torch.Tensor,
    selected_indices: torch.Tensor | None,
    *,
    beta: float,
    selected_soft_impostor_margin: float,
    max_pairs: int = 256,
    seed: int = 20260508,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if selected_indices is None or int(selected_indices.numel()) == 0:
        return zero_like_loss(z_prebinary), {
            "num_genuine_pairs": 0,
            "num_impostor_pairs": 0,
            "soft_genuine_mean": 0.0,
            "soft_impostor_mean": 0.0,
            "status": "selected_bits_unavailable",
        }

    selected = selected_indices.to(z_prebinary.device)
    soft = torch.tanh(float(beta) * z_prebinary.index_select(dim=1, index=selected))
    n = int(soft.shape[0])
    if n < 2:
        return zero_like_loss(z_prebinary), {
            "num_genuine_pairs": 0,
            "num_impostor_pairs": 0,
            "soft_genuine_mean": 0.0,
            "soft_impostor_mean": 0.0,
            "status": "batch_too_small",
        }

    pair_grid = torch.triu_indices(n, n, offset=1, device=soft.device)
    same = labels[pair_grid[0]] == labels[pair_grid[1]]
    genuine_pairs = pair_grid[:, same].T
    impostor_pairs = pair_grid[:, ~same].T
    genuine_pairs = _sample_pair_indices(genuine_pairs, max_pairs=max_pairs, seed=int(seed) + 17)
    impostor_pairs = _sample_pair_indices(impostor_pairs, max_pairs=max_pairs, seed=int(seed) + 29)

    losses = []
    genuine_mean = torch.zeros((), dtype=soft.dtype, device=soft.device)
    impostor_mean = torch.zeros((), dtype=soft.dtype, device=soft.device)
    if int(genuine_pairs.shape[0]) > 0:
        sg_a = soft.index_select(0, genuine_pairs[:, 0])
        sg_b = soft.index_select(0, genuine_pairs[:, 1])
        genuine_dist = torch.mean((1.0 - sg_a * sg_b) / 2.0, dim=1)
        genuine_mean = torch.mean(genuine_dist)
        losses.append(genuine_mean)
    if int(impostor_pairs.shape[0]) > 0:
        si_a = soft.index_select(0, impostor_pairs[:, 0])
        si_b = soft.index_select(0, impostor_pairs[:, 1])
        impostor_dist = torch.mean((1.0 - si_a * si_b) / 2.0, dim=1)
        impostor_mean = torch.mean(impostor_dist)
        losses.append(torch.mean(F.relu(float(selected_soft_impostor_margin) - impostor_dist)))

    if not losses:
        total = zero_like_loss(z_prebinary)
        status = "no_pairs"
    else:
        total = sum(losses)
        status = "ok"
    return total, {
        "num_genuine_pairs": int(genuine_pairs.shape[0]),
        "num_impostor_pairs": int(impostor_pairs.shape[0]),
        "soft_genuine_mean": float(genuine_mean.detach().cpu().item()),
        "soft_impostor_mean": float(impostor_mean.detach().cpu().item()),
        "status": status,
    }


def decorrelation_loss(z_prebinary: torch.Tensor, beta: float) -> torch.Tensor:
    soft = torch.tanh(float(beta) * z_prebinary)
    centered = soft - torch.mean(soft, dim=0, keepdim=True)
    denom = torch.clamp(torch.std(centered, dim=0, unbiased=False, keepdim=True), min=1e-6)
    normalized = centered / denom
    corr = normalized.T @ normalized / max(1, int(normalized.shape[0]))
    offdiag = corr - torch.diag(torch.diag(corr))
    return torch.mean(offdiag ** 2)
