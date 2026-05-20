from __future__ import annotations

import torch
import torch.nn as nn

from bio.chaotic_system_cui_3_v1.chaos_nn.mlp_key_transform import MLPKeyTransform
from bio.chaotic_system_cui_3_v1.chaos_nn.neural_chaos_block import NeuralChaosBlock
from bio.chaotic_system_cui_3_v1.config import ChaosModelConfig


class ChaoticTransformModel(nn.Module):
    def __init__(self, cfg: ChaosModelConfig, num_classes: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_classes = int(num_classes)
        if cfg.model_type == "mlp":
            self.transform = MLPKeyTransform(cfg)
        elif cfg.model_type == "chaos":
            self.transform = NeuralChaosBlock(cfg)
        else:
            raise ValueError(f"unknown model_type: {cfg.model_type}")
        self.classifier = nn.Linear(cfg.template_dim, self.num_classes) if self.num_classes > 0 else None

    def forward(
        self,
        z: torch.Tensor,
        key_vec: torch.Tensor,
        return_trajectory: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        outputs = self.transform(z, key_vec, return_trajectory=return_trajectory)
        if self.classifier is not None:
            outputs["logits"] = self.classifier(outputs["protected_embedding"])
        return outputs
