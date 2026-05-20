from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, scale: float = 30.0, margin: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)
        self.margin = float(margin)

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(features, dim=1), F.normalize(self.weight, dim=1)).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        if labels is None:
            return cosine * self.scale
        theta = torch.acos(cosine)
        target = torch.cos(theta + self.margin)
        one_hot = F.one_hot(labels.long(), num_classes=cosine.size(1)).to(dtype=cosine.dtype, device=cosine.device)
        logits = cosine * (1.0 - one_hot) + target * one_hot
        return logits * self.scale


class ArcFaceLoss(nn.Module):
    def __init__(self, in_features: int, num_classes: int, scale: float = 30.0, margin: float = 0.3):
        super().__init__()
        self.head = ArcFaceHead(in_features, num_classes, scale=scale, margin=margin)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.head(features, labels)
        return F.cross_entropy(logits, labels.long()), logits

