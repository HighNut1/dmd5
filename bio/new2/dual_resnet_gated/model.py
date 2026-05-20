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
    ALPHA_GATE_BALANCE,
    BACKBONE_A,
    BACKBONE_B,
    GATE_HIDDEN_DIM,
    HASH_BIT,
    PRETRAINED,
)


class DualResNetGatedHashNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hash_bit: int = HASH_BIT,
        pretrained: bool = True,
        backbone_a: str = BACKBONE_A,
        backbone_b: str = BACKBONE_B,
        alpha_diversity: float = ALPHA_DIVERSITY,
        alpha_gate_balance: float = ALPHA_GATE_BALANCE,
        gate_hidden_dim: int = GATE_HIDDEN_DIM,
    ):
        super().__init__()
        self.hash_bit = int(hash_bit)
        self.num_classes = int(num_classes)
        self.alpha_diversity = float(alpha_diversity)
        self.alpha_gate_balance = float(alpha_gate_balance)

        self.backbone_a, in_a = build_resnet_backbone(backbone_a, pretrained=pretrained)
        self.backbone_b, in_b = build_resnet_backbone(backbone_b, pretrained=pretrained)

        self.branch_proj_a = nn.Linear(in_a, self.hash_bit)
        self.branch_proj_b = nn.Linear(in_b, self.hash_bit)
        self.gate = nn.Sequential(
            nn.Linear(in_a + in_b, gate_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden_dim, self.hash_bit),
            nn.Sigmoid(),
        )
        self.classifier = nn.Linear(self.hash_bit, self.num_classes)

    def forward(self, x: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        feat_a = flatten_backbone_output(self.backbone_a(x))
        feat_b = flatten_backbone_output(self.backbone_b(x))

        z_a = self.branch_proj_a(feat_a)
        z_b = self.branch_proj_b(feat_b)
        gate = self.gate(torch.cat([feat_a, feat_b], dim=1))
        z_prebinary = gate * z_a + (1.0 - gate) * z_b
        hash_code = torch.tanh(beta * z_prebinary)
        logits = self.classifier(hash_code)

        return {
            "branch_a_features": feat_a,
            "branch_b_features": feat_b,
            "branch_a_prebinary": z_a,
            "branch_b_prebinary": z_b,
            "gate": gate,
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
        gate_mean = torch.mean(outputs["gate"], dim=0)
        raw_gate_balance = torch.mean((gate_mean - 0.5).pow(2))

        weighted_diversity = self.alpha_diversity * raw_diversity
        weighted_gate_balance = self.alpha_gate_balance * raw_gate_balance
        total = weighted_diversity + weighted_gate_balance
        return total, {
            "diversity": raw_diversity.detach(),
            "gate_balance": raw_gate_balance.detach(),
            "loss_diversity": weighted_diversity.detach(),
            "loss_gate_balance": weighted_gate_balance.detach(),
        }


def build_model(num_classes: int, hash_bit: int = HASH_BIT, pretrained: bool = PRETRAINED):
    return DualResNetGatedHashNet(
        num_classes=num_classes,
        hash_bit=hash_bit,
        pretrained=pretrained,
    )


if __name__ == "__main__":
    model = build_model(num_classes=70, hash_bit=1024, pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    outputs = model(dummy, beta=10.0)
    print("hash_code:", tuple(outputs["hash_code"].shape))
    print("gate:", tuple(outputs["gate"].shape))
    print("logits:", tuple(outputs["logits"].shape))
