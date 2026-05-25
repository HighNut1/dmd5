"""Ridge-Minutiae Domain-Generalized KOST-compatible upstream model."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34

from . import AUX, ROOT, write_json
from .domain_generalization import MixStyle, grad_reverse


class HashLayer(nn.Module):
    def __init__(self, in_dim: int = 512, out_dim: int = 1024) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class GlobalBase(nn.Module):
    def __init__(self, num_classes: int, output_dim: int = 1024, mixstyle: bool = False) -> None:
        super().__init__()
        base = resnet34(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.mixstyle = MixStyle(p=0.5) if mixstyle else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.hash_layer = HashLayer(512, output_dim)
        self.classifier = nn.Linear(output_dim, num_classes)

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.mixstyle(feat)

    def forward_global(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.feature_map(x)
        g = self.pool(feat).flatten(1)
        z = self.hash_layer(g)
        logits = self.classifier(torch.tanh(z))
        return z, g, logits


class LocalEncoder(nn.Module):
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


def fixed_5_crops(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    ch = max(int(h * 0.62), 16)
    cw = max(int(w * 0.62), 16)
    coords = [(0, 0), (0, w - cw), (h - ch, 0), (h - ch, w - cw), ((h - ch) // 2, (w - cw) // 2)]
    crops = [F.interpolate(x[:, :, y : y + ch, xx : xx + cw], size=(48, 48), mode="bilinear", align_corners=False) for y, xx in coords]
    return torch.stack(crops, dim=1)


class RMDGModel(nn.Module):
    def __init__(self, num_classes: int, group_name: str, use_dg: bool = False, use_enh: bool = False, use_proxy: bool = False) -> None:
        super().__init__()
        self.group_name = group_name
        self.use_dg = use_dg
        self.use_enh = use_enh
        self.use_proxy = use_proxy
        self.global_branch = nn.Module()
        self.global_branch.base_model = GlobalBase(num_classes, output_dim=1024, mixstyle=use_dg)
        self.local_encoder = LocalEncoder(128)
        self.local_to_global = nn.Linear(128, 512)
        fusion_dim = 512 * 4
        self.fusion = nn.Sequential(nn.Linear(fusion_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, 1024))
        self.classifier = nn.Linear(1024, num_classes)
        self.domain_head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(inplace=True), nn.Linear(128, 2))
        self.enh_decoder = nn.Sequential(nn.Linear(1024, 24 * 24), nn.Sigmoid()) if use_enh else None
        self.proxy_head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(inplace=True), nn.Linear(128, 8)) if use_proxy else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        _, g, _ = self.global_branch.base_model.forward_global(x)
        tokens, local_summary = self.local_encoder(fixed_5_crops(x))
        l = self.local_to_global(local_summary)
        fused = torch.cat([g, l, torch.abs(g - l), g * l], dim=1)
        prebinary_z = self.fusion(fused)
        logits = self.classifier(torch.tanh(prebinary_z))
        domain_logits = self.domain_head(grad_reverse(prebinary_z, 0.1)) if self.use_dg else self.domain_head(prebinary_z.detach())
        out = {
            "prebinary_z": prebinary_z,
            "global_embedding": g,
            "local_tokens": tokens,
            "local_summary": l,
            "logits": logits,
            "domain_logits": domain_logits,
            "soft_binary": torch.tanh(prebinary_z),
        }
        if self.enh_decoder is not None:
            out["enhancement"] = self.enh_decoder(prebinary_z).reshape(x.shape[0], 1, 24, 24)
        if self.proxy_head is not None:
            out["proxy_logits"] = self.proxy_head(prebinary_z)
        return out


def build_model(group: dict[str, Any], num_classes: int) -> RMDGModel:
    name = group["group"]
    return RMDGModel(
        num_classes=num_classes,
        group_name=name,
        use_dg=name in {"G2_rmdg_dg", "G3_rmdg_enh", "G4_rmdg_minu_proxy", "G5_teacher_distill_large"},
        use_enh=name == "G3_rmdg_enh",
        use_proxy=name == "G4_rmdg_minu_proxy",
    )


def configure_trainable(model: RMDGModel, train_layer4: bool = True) -> dict[str, int]:
    for p in model.parameters():
        p.requires_grad = False
    scopes = ["local_encoder", "local_to_global", "fusion", "classifier", "domain_head", "enh_decoder", "proxy_head"]
    if train_layer4:
        scopes.append("global_branch.base_model.backbone.7")
    for name, p in model.named_parameters():
        if any(name.startswith(scope) for scope in scopes):
            p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": int(trainable), "total_params": int(total)}


def write_architecture_manifest(config: dict[str, Any], groups: list[dict[str, Any]], num_classes: int, init_report: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "selected_init": init_report.get("selected_init_rel"),
        "global_branch": "ResNet34-compatible shared backbone",
        "local_branch": "repo multiview patch generator available; fixed 5-crop fallback used for smoke implementation",
        "multiview_resource_available": (AUX / "multiview_patch_generator_aux.py").exists(),
        "enhancement_aux": "enabled for G3 only",
        "proxy_head": "G4 only; skipped unless pseudo labels available and gate permits",
        "domain_head": "MixStyle + CORAL + optional small GRL domain classifier for G2/G3",
        "fusion": "concat([g,l,abs(g-l),g*l]) -> MLP -> prebinary_z",
        "prebinary_shape": "[B,1024]",
        "KOST_compatible": True,
        "single_vector_deploy_export_only": True,
        "local_token_deploy_export_disabled": True,
        "num_classes": num_classes,
        "groups": [g["group"] for g in groups],
    }
    write_json(ROOT / "results/model_architecture_manifest.json", payload)
    return payload

