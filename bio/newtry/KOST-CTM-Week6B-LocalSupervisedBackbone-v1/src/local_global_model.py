"""KOST-compatible local/global supervised model."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34

from . import ROOT, write_json


class HashLayer(nn.Module):
    def __init__(self, in_dim: int = 512, out_dim: int = 1024) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class GlobalBaseModel(nn.Module):
    def __init__(self, num_classes: int, output_dim: int = 1024) -> None:
        super().__init__()
        base = resnet34(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.hash_layer = HashLayer(512, output_dim)
        self.classifier = nn.Linear(output_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        pooled = self.pool(feat).flatten(1)
        return pooled

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_embedding = self.forward_features(x)
        prebinary_z = self.hash_layer(global_embedding)
        logits = self.classifier(torch.tanh(prebinary_z))
        return prebinary_z, global_embedding, logits


class GlobalBranch(nn.Module):
    def __init__(self, num_classes: int, output_dim: int = 1024) -> None:
        super().__init__()
        self.base_model = GlobalBaseModel(num_classes, output_dim)


class LocalCropEncoder(nn.Module):
    def __init__(self, out_dim: int = 128) -> None:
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
        self.proj = nn.Linear(128, out_dim)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        b, n, c, h, w = crops.shape
        x = crops.reshape(b * n, c, h, w)
        feat = self.net(x).flatten(1)
        tok = self.proj(feat).reshape(b, n, -1)
        return tok


def fixed_5_crops(x: torch.Tensor, crop_ratio: float = 0.62) -> torch.Tensor:
    b, c, h, w = x.shape
    ch = max(int(h * crop_ratio), 16)
    cw = max(int(w * crop_ratio), 16)
    coords = [
        (0, 0),
        (0, w - cw),
        (h - ch, 0),
        (h - ch, w - cw),
        ((h - ch) // 2, (w - cw) // 2),
    ]
    crops = []
    for y, xx in coords:
        crop = x[:, :, y : y + ch, xx : xx + cw]
        crops.append(F.interpolate(crop, size=(48, 48), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


class LocalGlobalModel(nn.Module):
    def __init__(self, num_classes: int, candidate_name: str, output_dim: int = 1024, local_branch: bool = False) -> None:
        super().__init__()
        self.candidate_name = candidate_name
        self.local_branch_enabled = local_branch
        self.global_branch = GlobalBranch(num_classes, output_dim)
        if local_branch:
            self.local_encoder = LocalCropEncoder(128)
            self.local_fusion = nn.Sequential(
                nn.Linear(output_dim + 128, output_dim),
                nn.ReLU(inplace=True),
                nn.Linear(output_dim, output_dim),
            )
            self.local_classifier = nn.Linear(output_dim, num_classes)
        else:
            self.local_encoder = None
            self.local_fusion = None
            self.local_classifier = None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        prebinary_z, global_embedding, logits = self.global_branch.base_model(x)
        local_tokens = torch.empty(x.shape[0], 0, 128, device=x.device)
        if self.local_branch_enabled and self.local_encoder is not None and self.local_fusion is not None:
            local_tokens = self.local_encoder(fixed_5_crops(x))
            local_mean = local_tokens.mean(dim=1)
            delta = self.local_fusion(torch.cat([prebinary_z, local_mean], dim=1))
            prebinary_z = prebinary_z + 0.25 * delta
            logits = self.local_classifier(torch.tanh(prebinary_z)) if self.local_classifier is not None else logits
        return {
            "prebinary_z": prebinary_z,
            "global_embedding": global_embedding,
            "local_tokens": local_tokens,
            "logits": logits,
            "soft_binary": torch.tanh(prebinary_z),
            "hard_binary": torch.sign(prebinary_z),
        }


def build_model(candidate: dict[str, Any], num_classes: int) -> LocalGlobalModel:
    local = candidate["name"] in {"B2_local_global_1k", "B3_domain_balanced_1k", "B4_active_overlap_aux_1k"}
    return LocalGlobalModel(num_classes=num_classes, candidate_name=candidate["name"], local_branch=local)


def configure_trainable(model: LocalGlobalModel, train_layer4: bool = True) -> dict[str, int]:
    for p in model.parameters():
        p.requires_grad = False
    scopes = ["global_branch.base_model.hash_layer", "global_branch.base_model.classifier"]
    if train_layer4:
        scopes.append("global_branch.base_model.backbone.7")
    if model.local_branch_enabled:
        scopes.extend(["local_encoder", "local_fusion", "local_classifier"])
    for name, p in model.named_parameters():
        if any(name.startswith(scope) for scope in scopes):
            p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": int(trainable), "total_params": int(total)}


def write_architecture_manifest(candidates: list[dict[str, Any]], num_classes: int, config: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "architecture": "ResNet34-compatible global branch with optional fixed-5-crop lightweight local encoder",
        "num_classes": num_classes,
        "prebinary_shape": "[B,1024]",
        "KOST_compatible": True,
        "KOST_wrapper_inside_model": False,
        "local_branch_candidates": ["B2_local_global_1k", "B3_domain_balanced_1k", "B4_active_overlap_aux_1k"],
        "candidate_models": {c["name"]: ("local_global" if c["name"].startswith(("B2", "B3", "B4")) else "global_only") for c in candidates},
        "image_size": config.get("training", {}).get("image_size", 96),
    }
    write_json(ROOT / "results/model_architecture_manifest.json", payload)
    return payload

