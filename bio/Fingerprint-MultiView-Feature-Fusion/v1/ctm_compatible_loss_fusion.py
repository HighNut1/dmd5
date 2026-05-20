from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def pair_indices(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = labels.view(-1)
    n = int(labels.numel())
    gi, gj, ii, ij = [], [], [], []
    for a in range(n):
        for b in range(a + 1, n):
            if bool(labels[a].item() == labels[b].item()):
                gi.append(a)
                gj.append(b)
            else:
                ii.append(a)
                ij.append(b)
    device = labels.device
    return (
        torch.as_tensor(gi, dtype=torch.long, device=device),
        torch.as_tensor(gj, dtype=torch.long, device=device),
        torch.as_tensor(ii, dtype=torch.long, device=device),
        torch.as_tensor(ij, dtype=torch.long, device=device),
    )


def ctm_compatible_loss(
    soft_binary: torch.Tensor,
    labels: torch.Tensor,
    selected_bits: torch.Tensor,
    weights: torch.Tensor,
    *,
    margin: float = 0.10,
    topk_positive: int = 16,
    topk_negative: int = 32,
) -> tuple[torch.Tensor, dict[str, float | int | bool]]:
    gi, gj, ii, ij = pair_indices(labels)
    if gi.numel() == 0 or ii.numel() == 0:
        zero = soft_binary.sum() * 0.0
        return zero, {
            "ctm_pair_loss_active": False,
            "ctm_genuine_mean": math.nan,
            "ctm_impostor_mean": math.nan,
            "ctm_hard_genuine_mean": math.nan,
            "ctm_hard_impostor_mean": math.nan,
            "num_genuine_pairs": int(gi.numel()),
            "num_impostor_pairs": int(ii.numel()),
        }
    s = soft_binary[:, selected_bits.long()]
    w = weights.to(device=soft_binary.device, dtype=soft_binary.dtype)
    w = w / w.sum().clamp_min(1e-12)

    def dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = (1.0 - s[a] * s[b]) / 2.0
        return torch.sum(d * w[None, :], dim=1)

    genuine = dist(gi, gj)
    impostor = dist(ii, ij)
    hard_g = torch.topk(genuine, k=min(int(topk_positive), genuine.numel()), largest=True).values
    hard_i = torch.topk(impostor, k=min(int(topk_negative), impostor.numel()), largest=False).values
    loss = F.relu(float(margin) + hard_g.mean() - hard_i.mean())
    return loss, {
        "ctm_pair_loss_active": True,
        "ctm_genuine_mean": float(genuine.detach().mean().cpu()),
        "ctm_impostor_mean": float(impostor.detach().mean().cpu()),
        "ctm_hard_genuine_mean": float(hard_g.detach().mean().cpu()),
        "ctm_hard_impostor_mean": float(hard_i.detach().mean().cpu()),
        "num_genuine_pairs": int(genuine.numel()),
        "num_impostor_pairs": int(impostor.numel()),
    }

