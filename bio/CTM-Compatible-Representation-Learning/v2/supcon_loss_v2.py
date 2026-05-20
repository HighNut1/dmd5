from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, bool]:
        features = F.normalize(features, dim=1)
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).to(features.device)
        logits = torch.matmul(features, features.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        logits_mask = torch.ones_like(mask, dtype=torch.float32) - torch.eye(mask.size(0), device=features.device)
        positive_mask = mask.float() * logits_mask
        positive_count = positive_mask.sum(dim=1)
        active = bool((positive_count > 0).any().item())
        if not active:
            return features.sum() * 0.0, False
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_count.clamp_min(1.0)
        loss = -mean_log_prob_pos[positive_count > 0].mean()
        return loss, True
