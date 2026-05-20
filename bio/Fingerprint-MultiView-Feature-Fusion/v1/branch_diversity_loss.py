from __future__ import annotations

import torch
import torch.nn.functional as F


def branch_diversity_loss(z_global: torch.Tensor | None, z_local: torch.Tensor | None) -> tuple[torch.Tensor, dict[str, float]]:
    if z_global is None or z_local is None:
        zero = (z_global.sum() if z_global is not None else torch.tensor(0.0)) * 0.0
        return zero, {"branch_cosine_mean": float("nan"), "branch_cosine_std": float("nan")}
    cos = torch.sum(F.normalize(z_global, dim=1) * F.normalize(z_local, dim=1), dim=1)
    return torch.mean(cos * cos), {
        "branch_cosine_mean": float(cos.detach().mean().cpu()),
        "branch_cosine_std": float(cos.detach().std(unbiased=False).cpu()),
    }

