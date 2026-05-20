from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _as_long_indices(selected_indices: torch.Tensor, device: torch.device) -> torch.Tensor:
    return selected_indices.to(device=device, dtype=torch.long).view(-1)


def _as_weights(weights: torch.Tensor | None, count: int, device: torch.device) -> torch.Tensor:
    if weights is None:
        return torch.ones(count, dtype=torch.float32, device=device)
    out = weights.to(device=device, dtype=torch.float32).view(-1)
    if out.numel() != count:
        raise ValueError(f"weights length {out.numel()} does not match selected bit count {count}")
    return out.clamp_min(0.0)


def soft_selected_weighted_hamming(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    selected_indices: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    beta: float = 1.0,
) -> torch.Tensor:
    """Return per-pair soft weighted Hamming distance over selected CTM bits."""
    if z_a.shape != z_b.shape:
        raise ValueError(f"z_a and z_b must share shape, got {tuple(z_a.shape)} and {tuple(z_b.shape)}")
    selected = _as_long_indices(selected_indices, z_a.device)
    if selected.numel() == 0:
        return z_a.new_zeros((z_a.shape[0],))
    w = _as_weights(weights, int(selected.numel()), z_a.device)
    s_a = torch.tanh(float(beta) * z_a).index_select(1, selected)
    s_b = torch.tanh(float(beta) * z_b).index_select(1, selected)
    per_bit = (1.0 - s_a * s_b) * 0.5
    denom = torch.sum(w).clamp_min(1e-8)
    return torch.sum(per_bit * w.view(1, -1), dim=1) / denom


def pair_distance_summary(
    z: torch.Tensor,
    genuine_pairs: torch.Tensor,
    impostor_pairs: torch.Tensor,
    selected_indices: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    beta: float = 1.0,
) -> dict[str, Any]:
    genuine_dist = None
    impostor_dist = None
    genuine_mean = z.new_tensor(float("nan"))
    impostor_mean = z.new_tensor(float("nan"))
    if genuine_pairs.numel() > 0:
        genuine_dist = soft_selected_weighted_hamming(
            z[genuine_pairs[:, 0]],
            z[genuine_pairs[:, 1]],
            selected_indices,
            weights,
            beta=beta,
        )
        genuine_mean = genuine_dist.mean()
    if impostor_pairs.numel() > 0:
        impostor_dist = soft_selected_weighted_hamming(
            z[impostor_pairs[:, 0]],
            z[impostor_pairs[:, 1]],
            selected_indices,
            weights,
            beta=beta,
        )
        impostor_mean = impostor_dist.mean()
    gap = impostor_mean - genuine_mean if torch.isfinite(genuine_mean) and torch.isfinite(impostor_mean) else z.new_tensor(float("nan"))
    return {
        "genuine_distances": genuine_dist,
        "impostor_distances": impostor_dist,
        "genuine_mean": genuine_mean,
        "impostor_mean": impostor_mean,
        "gap": gap,
    }


def relu_margin(value: torch.Tensor) -> torch.Tensor:
    return F.relu(value)
