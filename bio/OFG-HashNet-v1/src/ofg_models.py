from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torchvision.models as models


class TanhHashLayer(nn.Module):
    def __init__(self, in_features: int, hash_bit: int):
        super().__init__()
        self.fc = nn.Linear(in_features, hash_bit)

    def forward(self, x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        return torch.tanh(float(beta) * self.fc(x))


class RGBHashNet(nn.Module):
    def __init__(self, num_classes: int, hash_bit: int = 1024, input_channels: int = 3):
        super().__init__()
        resnet = models.resnet34(weights=None)
        if input_channels != 3:
            resnet.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.hash_layer = TanhHashLayer(resnet.fc.in_features, hash_bit)
        self.classifier = nn.Linear(hash_bit, num_classes)
        self.input_channels = int(input_channels)

    def forward(self, image: torch.Tensor, priors: torch.Tensor | None = None, beta: float = 1.0):
        if self.input_channels == 6:
            if priors is None:
                raise ValueError("6-channel OFG model requires priors")
            x = torch.cat([image, priors], dim=1)
        else:
            x = image
        features = self.backbone(x).flatten(1)
        z = self.hash_layer.fc(features)
        soft_binary = torch.tanh(float(beta) * z)
        logits = self.classifier(soft_binary)
        diagnostics = {
            "prior_branch_active": self.input_channels == 6,
            "gate_mean": None,
            "gate_std": None,
            "alpha_value": None,
            "prior_feature_norm": None if priors is None else float(priors.detach().norm(dim=1).mean().cpu().item()),
            "gate_saturation_ratio": None,
        }
        return z, soft_binary, logits, diagnostics


class DualStreamGateHashNet(nn.Module):
    def __init__(self, num_classes: int, hash_bit: int = 1024, alpha_init: float = 0.1):
        super().__init__()
        resnet = models.resnet34(weights=None)
        self.image_conv = resnet.conv1
        self.image_bn = resnet.bn1
        self.image_relu = resnet.relu
        self.image_maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        self.prior_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.gate_conv = nn.Conv2d(64, 64, kernel_size=1, bias=True)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))
        self.hash_layer = TanhHashLayer(resnet.fc.in_features, hash_bit)
        self.classifier = nn.Linear(hash_bit, num_classes)
        self._last_diagnostics: dict[str, Any] = {}

    def forward(self, image: torch.Tensor, priors: torch.Tensor | None = None, beta: float = 1.0):
        if priors is None:
            raise ValueError("Dual-stream gate model requires priors")
        image_feature = self.image_maxpool(self.image_relu(self.image_bn(self.image_conv(image))))
        prior_feature = self.prior_stem(priors)
        gate = torch.sigmoid(self.gate_conv(prior_feature))
        fused = image_feature * (1.0 + self.alpha * gate)
        x = self.layer1(fused)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        features = self.avgpool(x).flatten(1)
        z = self.hash_layer.fc(features)
        soft_binary = torch.tanh(float(beta) * z)
        logits = self.classifier(soft_binary)
        gate_detached = gate.detach()
        prior_feature_detached = prior_feature.detach()
        diagnostics = {
            "prior_branch_active": True,
            "gate_mean": float(gate_detached.mean().cpu().item()),
            "gate_std": float(gate_detached.std(unbiased=False).cpu().item()),
            "alpha_value": float(self.alpha.detach().cpu().item()),
            "prior_feature_norm": float(prior_feature_detached.norm(dim=1).mean().cpu().item()),
            "gate_saturation_ratio": float(((gate_detached < 0.05) | (gate_detached > 0.95)).float().mean().cpu().item()),
        }
        self._last_diagnostics = diagnostics
        return z, soft_binary, logits, diagnostics


def create_model(group: str, num_classes: int, hash_bit: int = 1024) -> nn.Module:
    if group in {"G0_R0_replay", "G1_RGB_train_control"}:
        # G0 loads the original 100-class R0 classifier in model_loader; G1 uses split-local classes.
        return RGBHashNet(num_classes=num_classes, hash_bit=hash_bit, input_channels=3)
    if group == "G2_OFG_multichannel":
        return RGBHashNet(num_classes=num_classes, hash_bit=hash_bit, input_channels=6)
    if group == "G3_OFG_dualstream_gate":
        return DualStreamGateHashNet(num_classes=num_classes, hash_bit=hash_bit, alpha_init=0.1)
    raise ValueError(f"unknown group: {group}")
