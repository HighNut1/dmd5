"""ACP-KOST training losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def compute(out: dict[str, torch.Tensor], labels: torch.Tensor, config: dict[str, Any], token_consistency: bool) -> dict[str, torch.Tensor]:
    weights = config.get("loss_weights", {})
    soft = out["soft_binary"]
    logits = out["logits"]
    ce = F.cross_entropy(logits, labels)
    bin_loss = torch.mean((torch.abs(soft) - 1.0) ** 2)
    balance = torch.mean(torch.mean(soft, dim=0) ** 2)
    pre_l2 = torch.mean(out["prebinary_z"] ** 2)
    token_loss = torch.tensor(0.0, device=soft.device)
    if token_consistency:
        token_loss = torch.mean(torch.var(out["protected_domain_token"], dim=0))
    total = (
        float(weights.get("id", 1.0)) * ce
        + float(weights.get("binarization", 0.05)) * bin_loss
        + float(weights.get("balance", 0.01)) * balance
        + float(weights.get("prebinary_l2", 0.0001)) * pre_l2
        + float(weights.get("token_consistency", 0.05)) * token_loss
    )
    return {"total": total, "id": ce, "binarization": bin_loss, "balance": balance, "prebinary_l2": pre_l2, "token_consistency": token_loss}
