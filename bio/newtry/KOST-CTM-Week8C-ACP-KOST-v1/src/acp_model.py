"""ACP-KOST dual-branch model."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34

from .alignment import extract_alignment
from .enhancement import enhance


class HashLayer(nn.Module):
    def __init__(self, in_dim: int = 512, out_dim: int = 1024) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TextureBase(nn.Module):
    def __init__(self, output_dim: int = 1024) -> None:
        super().__init__()
        base = resnet34(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.hash_layer = HashLayer(512, output_dim)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        g = self.pool(feat).flatten(1)
        z = self.hash_layer(g)
        return z, g


class LocalDenseBranch(nn.Module):
    def __init__(self, token_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, token_dim)
        self.attn = nn.Linear(token_dim, 1)

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, c, h, w = crops.shape
        x = crops.reshape(b * n, c, h, w)
        tokens = self.proj(self.net(x).flatten(1)).reshape(b, n, -1)
        weights = torch.softmax(self.attn(tokens).squeeze(-1), dim=1)
        summary = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return tokens, summary


def fixed_crops(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    ch = max(int(h * 0.62), 16)
    cw = max(int(w * 0.62), 16)
    coords = [(0, 0), (0, w - cw), (h - ch, 0), (h - ch, w - cw), ((h - ch) // 2, (w - cw) // 2)]
    crops = [F.interpolate(x[:, :, y : y + ch, xx : xx + cw], size=(48, 48), mode="bilinear", align_corners=False) for y, xx in coords]
    return torch.stack(crops, dim=1)


class ACPKOSTModel(nn.Module):
    def __init__(self, num_classes: int, config: dict[str, Any], experiment: dict[str, Any]) -> None:
        super().__init__()
        dim = int(config.get("model", {}).get("prebinary_dim", 1024))
        local_dim = int(config.get("model", {}).get("local_dim", 128))
        self.experiment_id = experiment["experiment_id"]
        self.use_alignment = experiment.get("uses_alignment") is True or str(experiment.get("uses_alignment")).lower() == "true"
        self.use_local = experiment.get("uses_local_branch") is True or str(experiment.get("uses_local_branch")).lower() == "true"
        self.use_token_consistency = experiment.get("uses_token_consistency") is True or str(experiment.get("uses_token_consistency")).lower() == "true"
        self.fbp_enabled = bool(config.get("model", {}).get("fbp_enabled", False))
        self.ndb_enabled = bool(config.get("model", {}).get("ndb_enabled", False))
        self.enhancement_enabled = bool(config.get("model", {}).get("enhancement_enabled_by_default", False))
        self.global_branch = nn.Module()
        self.global_branch.base_model = TextureBase(output_dim=dim)
        self.local_branch = LocalDenseBranch(local_dim)
        self.local_to_global = nn.Linear(local_dim, 512)
        self.domain_token = nn.Embedding(2, local_dim)
        self.token_to_global = nn.Linear(local_dim, 512)
        fusion_dim = 512 * 4
        self.fusion = nn.Sequential(nn.Linear(fusion_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, dim))
        self.hash_head = nn.Linear(dim, dim)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor, domains: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if domains is None:
            domains = torch.zeros((x.shape[0],), dtype=torch.long, device=x.device)
        align = extract_alignment(x) if self.use_alignment else {"roi": x}
        img = enhance(align["roi"], self.enhancement_enabled)
        _, g = self.global_branch.base_model.forward_features(img)
        if self.use_local:
            local_tokens, local_summary = self.local_branch(fixed_crops(img))
            l = self.local_to_global(local_summary)
        else:
            local_tokens = torch.zeros((x.shape[0], 1, 128), device=x.device, dtype=x.dtype)
            l = torch.zeros_like(g)
        token = self.token_to_global(self.domain_token(domains.clamp(min=0, max=1)))
        fused = torch.cat([g, l, torch.abs(g - l), g * l + token], dim=1)
        pre = self.fusion(fused)
        z = self.hash_head(pre)
        soft = torch.tanh(z)
        logits = self.classifier(soft)
        return {
            "prebinary_z": z,
            "soft_binary": soft,
            "logits": logits,
            "texture_embedding": g,
            "local_tokens": local_tokens,
            "protected_domain_token": token,
            "fbp_enabled": torch.tensor(self.fbp_enabled, device=x.device),
            "ndb_enabled": torch.tensor(self.ndb_enabled, device=x.device),
        }


def configure_trainable(model: ACPKOSTModel, train_backbone_layer4: bool = True) -> dict[str, int]:
    for p in model.parameters():
        p.requires_grad = False
    train_scopes = ["fusion", "hash_head", "classifier", "local_branch", "local_to_global", "domain_token", "token_to_global"]
    if train_backbone_layer4:
        train_scopes.append("global_branch.base_model.backbone.7")
    for name, p in model.named_parameters():
        if any(name.startswith(scope) for scope in train_scopes):
            p.requires_grad = True
    return {
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "total_params": int(sum(p.numel() for p in model.parameters())),
    }
