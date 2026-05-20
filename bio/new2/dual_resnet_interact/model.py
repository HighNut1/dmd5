from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


CURRENT_DIR = Path(__file__).resolve().parent
NEW2_DIR = CURRENT_DIR.parent
if str(NEW2_DIR) not in sys.path:
    sys.path.append(str(NEW2_DIR))

from shared import branch_diversity_penalty, build_resnet_backbone, flatten_backbone_output

from config import (
    ALPHA_DIVERSITY,
    BACKBONE_A,
    BACKBONE_B,
    FUSION_HIDDEN_DIM,
    HASH_BIT,
    INTERACTION_DIM,
    PRETRAINED,
)


class DualResNetInteractHashNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hash_bit: int = HASH_BIT,
        pretrained: bool = True,
        backbone_a: str = BACKBONE_A,
        backbone_b: str = BACKBONE_B,
        interaction_dim: int = INTERACTION_DIM,
        fusion_hidden_dim: int = FUSION_HIDDEN_DIM,
        alpha_diversity: float = ALPHA_DIVERSITY,
    ):
        super().__init__()
        self.hash_bit = int(hash_bit)
        self.num_classes = int(num_classes)
        self.alpha_diversity = float(alpha_diversity)

        self.backbone_a, in_a = build_resnet_backbone(backbone_a, pretrained=pretrained)
        self.backbone_b, in_b = build_resnet_backbone(backbone_b, pretrained=pretrained)

        self.branch_proj_a = nn.Linear(in_a, interaction_dim)
        self.branch_proj_b = nn.Linear(in_b, interaction_dim)
        self.fusion = nn.Sequential(
            nn.Linear(interaction_dim * 4, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden_dim, self.hash_bit),
        )
        self.classifier = nn.Linear(self.hash_bit, self.num_classes)

    def forward(self, x: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        feat_a = flatten_backbone_output(self.backbone_a(x))
        feat_b = flatten_backbone_output(self.backbone_b(x))

        z_a = self.branch_proj_a(feat_a)
        z_b = self.branch_proj_b(feat_b)
        fusion_input = torch.cat(
            [
                z_a,
                z_b,
                torch.abs(z_a - z_b),
                z_a * z_b,
            ],
            dim=1,
        )
        z_prebinary = self.fusion(fusion_input)
        hash_code = torch.tanh(beta * z_prebinary)
        logits = self.classifier(hash_code)

        return {
            "branch_a_features": feat_a,
            "branch_b_features": feat_b,
            "branch_a_prebinary": z_a,
            "branch_b_prebinary": z_b,
            "fusion_input": fusion_input,
            "z_prebinary": z_prebinary,
            "hash_code": hash_code,
            "logits": logits,
        }

    def compute_aux_loss(
        self,
        outputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raw_diversity = branch_diversity_penalty(
            outputs["branch_a_prebinary"],
            outputs["branch_b_prebinary"],
        )
        weighted = self.alpha_diversity * raw_diversity
        return weighted, {
            "diversity": raw_diversity.detach(),
            "loss_diversity": weighted.detach(),
        }


def build_model(num_classes: int, hash_bit: int = HASH_BIT, pretrained: bool = PRETRAINED):
    return DualResNetInteractHashNet(
        num_classes=num_classes,
        hash_bit=hash_bit,
        pretrained=pretrained,
    )


if __name__ == "__main__":
    model = build_model(num_classes=70, hash_bit=1024, pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    outputs = model(dummy, beta=10.0)
    print("hash_code:", tuple(outputs["hash_code"].shape))
    print("fusion_input:", tuple(outputs["fusion_input"].shape))
    print("logits:", tuple(outputs["logits"].shape))
