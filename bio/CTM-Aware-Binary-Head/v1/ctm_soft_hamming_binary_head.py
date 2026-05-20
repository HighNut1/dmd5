from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def zero_like(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.sum() * 0.0


def pair_soft_hamming_distances(
    outputs: dict[str, torch.Tensor],
    pair_a: torch.Tensor,
    pair_b: torch.Tensor,
    selected_indices: torch.Tensor,
    ctm_weights: torch.Tensor,
    *,
    use_reliability: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    if pair_a.numel() == 0 or pair_b.numel() == 0 or selected_indices.numel() == 0:
        return torch.empty((0,), dtype=outputs["soft_binary"].dtype, device=outputs["soft_binary"].device)
    idx = selected_indices.to(device=outputs["soft_binary"].device, dtype=torch.long)
    weights = ctm_weights.to(device=outputs["soft_binary"].device, dtype=outputs["soft_binary"].dtype)
    if weights.numel() == outputs["soft_binary"].shape[1]:
        weights = weights[idx]
    weights = torch.clamp(weights, min=float(eps))
    s = outputs["soft_binary"][:, idx]
    d_i = (1.0 - s[pair_a] * s[pair_b]) / 2.0
    if use_reliability:
        r = torch.clamp(outputs["reliability"][:, idx], min=float(eps), max=1.0)
        pair_weights = weights.unsqueeze(0) * torch.sqrt(r[pair_a] * r[pair_b])
    else:
        pair_weights = weights.unsqueeze(0).expand_as(d_i)
    return torch.sum(pair_weights * d_i, dim=1) / (torch.sum(pair_weights, dim=1) + float(eps))


def summarize_distances(genuine: torch.Tensor, impostor: torch.Tensor) -> dict[str, Any]:
    def mean_or_nan(values: torch.Tensor) -> float:
        return float(torch.mean(values).detach().cpu().item()) if values.numel() else math.nan

    def quantile_or_nan(values: torch.Tensor, q: float) -> float:
        if values.numel() == 0:
            return math.nan
        try:
            return float(torch.quantile(values.detach(), float(q)).detach().cpu().item())
        except Exception:
            sorted_values = torch.sort(values.detach())[0]
            idx = int(round((sorted_values.numel() - 1) * float(q)))
            return float(sorted_values[idx].detach().cpu().item())

    genuine_mean = mean_or_nan(genuine)
    impostor_mean = mean_or_nan(impostor)
    genuine_p90 = quantile_or_nan(genuine, 0.90)
    impostor_p10 = quantile_or_nan(impostor, 0.10)
    return {
        "genuine_mean": genuine_mean,
        "impostor_mean": impostor_mean,
        "mean_gap": (impostor_mean - genuine_mean) if not (math.isnan(genuine_mean) or math.isnan(impostor_mean)) else math.nan,
        "genuine_p90": genuine_p90,
        "impostor_p10": impostor_p10,
        "tail_gap": (impostor_p10 - genuine_p90) if not (math.isnan(genuine_p90) or math.isnan(impostor_p10)) else math.nan,
    }


def tail_gap_loss(genuine: torch.Tensor, impostor: torch.Tensor, *, m_gap: float = 0.10) -> torch.Tensor:
    if genuine.numel() == 0 or impostor.numel() == 0:
        ref = genuine if genuine.numel() else impostor
        return zero_like(ref)
    try:
        genuine_tail = torch.quantile(genuine, 0.90)
        impostor_tail = torch.quantile(impostor, 0.10)
    except Exception:
        g_count = max(1, int(math.ceil(0.10 * genuine.numel())))
        i_count = max(1, int(math.ceil(0.10 * impostor.numel())))
        genuine_tail = torch.mean(torch.topk(genuine, k=g_count, largest=True).values)
        impostor_tail = torch.mean(torch.topk(impostor, k=i_count, largest=False).values)
    return F.relu(float(m_gap) + genuine_tail - impostor_tail)
