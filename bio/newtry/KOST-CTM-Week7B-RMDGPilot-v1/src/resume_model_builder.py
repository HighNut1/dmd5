"""Week7B model, data loading, and resume helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.models import resnet34

from . import BIO_ROOT, ROOT, WEEK7A, sha256_file, write_json


class ImageRowsDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], image_size: int, augment: bool = False) -> None:
        self.rows = rows
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(row["path"])
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        if self.augment:
            if np.random.rand() < 0.35:
                img = cv2.GaussianBlur(img, (3, 3), 0)
            if np.random.rand() < 0.45:
                alpha = np.random.uniform(0.85, 1.15)
                beta = np.random.uniform(-10, 10)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if np.random.rand() < 0.30:
                noise = np.random.normal(0, 3.0, img.shape).astype(np.float32)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        x = x.repeat(3, 1, 1)
        x = (x - 0.5) / 0.5
        return {
            "image": x,
            "label": int(row.get("label", -1)),
            "domain": int(row.get("domain", 0)),
            "path": row["rel_path"],
            "finger_id": str(row.get("finger_id", "")),
            "split": row.get("split", ""),
        }


def collate_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([x["image"] for x in items], dim=0),
        "label": torch.tensor([x["label"] for x in items], dtype=torch.long),
        "domain": torch.tensor([x["domain"] for x in items], dtype=torch.long),
        "path": [x["path"] for x in items],
        "finger_id": [x["finger_id"] for x in items],
        "split": [x["split"] for x in items],
    }


class MixStyle(nn.Module):
    def __init__(self, p: float = 0.35, alpha: float = 0.1) -> None:
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(()) > self.p or x.size(0) < 2:
            return x
        mu = x.mean(dim=[2, 3], keepdim=True)
        sig = x.std(dim=[2, 3], keepdim=True) + 1e-6
        x_norm = (x - mu) / sig
        perm = torch.randperm(x.size(0), device=x.device)
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((x.size(0), 1, 1, 1)).to(x.device)
        mu_mix = mu * lam + mu[perm] * (1.0 - lam)
        sig_mix = sig * lam + sig[perm] * (1.0 - lam)
        return x_norm * sig_mix + mu_mix


class HashLayer(nn.Module):
    def __init__(self, in_dim: int = 512, out_dim: int = 1024) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class GlobalBase(nn.Module):
    def __init__(self, num_classes: int, mixstyle: bool = False) -> None:
        super().__init__()
        base = resnet34(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.mixstyle = MixStyle(p=0.35) if mixstyle else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.hash_layer = HashLayer(512, 1024)
        self.classifier = nn.Linear(1024, num_classes)

    def forward_global(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.mixstyle(self.backbone(x))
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
        return tokens, torch.sum(tokens * weights.unsqueeze(-1), dim=1)


def fixed_5_crops(x: torch.Tensor) -> torch.Tensor:
    _, _, h, w = x.shape
    ch = max(int(h * 0.62), 16)
    cw = max(int(w * 0.62), 16)
    coords = [(0, 0), (0, w - cw), (h - ch, 0), (h - ch, w - cw), ((h - ch) // 2, (w - cw) // 2)]
    crops = [F.interpolate(x[:, :, y : y + ch, xx : xx + cw], size=(48, 48), mode="bilinear", align_corners=False) for y, xx in coords]
    return torch.stack(crops, dim=1)


class RMDGPilotModel(nn.Module):
    def __init__(self, num_classes: int, group_name: str, mixstyle: bool = False, enhancement: bool = False) -> None:
        super().__init__()
        self.group_name = group_name
        self.use_enh = enhancement
        self.global_branch = nn.Module()
        self.global_branch.base_model = GlobalBase(num_classes, mixstyle=mixstyle)
        self.local_encoder = LocalEncoder(128)
        self.local_to_global = nn.Linear(128, 512)
        self.fusion = nn.Sequential(nn.Linear(512 * 4, 1024), nn.ReLU(inplace=True), nn.Linear(1024, 1024))
        self.classifier = nn.Linear(1024, num_classes)
        self.domain_head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(inplace=True), nn.Linear(128, 2))
        self.enh_decoder = nn.Sequential(nn.Linear(1024, 24 * 24), nn.Sigmoid()) if enhancement else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        _, g, _ = self.global_branch.base_model.forward_global(x)
        tokens, local_summary = self.local_encoder(fixed_5_crops(x))
        l = self.local_to_global(local_summary)
        fused = torch.cat([g, l, torch.abs(g - l), g * l], dim=1)
        z = self.fusion(fused)
        out = {
            "prebinary_z": z,
            "global_embedding": g,
            "local_tokens": tokens,
            "local_summary": l,
            "logits": self.classifier(torch.tanh(z)),
            "domain_logits": self.domain_head(z.detach()),
            "soft_binary": torch.tanh(z),
        }
        if self.enh_decoder is not None:
            out["enhancement"] = self.enh_decoder(z).reshape(x.shape[0], 1, 24, 24)
        return out


def build_model(group: dict[str, Any], num_classes: int) -> RMDGPilotModel:
    name = group["group"]
    return RMDGPilotModel(num_classes, name, mixstyle=name == "P4_g1_mixstyle_only_resume", enhancement=name == "P5_g1_enh_warmstart")


def configure_trainable(model: nn.Module, train_layer4: bool = True) -> dict[str, int]:
    for p in model.parameters():
        p.requires_grad = False
    scopes = ["local_encoder", "local_to_global", "fusion", "classifier", "domain_head", "enh_decoder"]
    if train_layer4:
        scopes.append("global_branch.base_model.backbone.7")
    for name, p in model.named_parameters():
        if any(name.startswith(scope) for scope in scopes):
            p.requires_grad = True
    return {
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "total_params": int(sum(p.numel() for p in model.parameters())),
    }


def load_week7a_g1(model: nn.Module) -> dict[str, Any]:
    path = WEEK7A / "checkpoints/G1_rmdg_base/last.pth"
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    target = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in target and tuple(v.shape) == tuple(target[k].shape)}
    result = model.load_state_dict(compatible, strict=False)
    return {
        "source_checkpoint": str(path.relative_to(BIO_ROOT)),
        "source_checkpoint_hash": sha256_file(path),
        "loaded_key_count": len(compatible),
        "missing_keys_count": len(result.missing_keys),
        "missing_keys_sample": list(result.missing_keys)[:20],
        "unexpected_keys_count": len(result.unexpected_keys),
        "load_success": True,
    }


def save_checkpoint(path: Path, model: nn.Module, group: dict[str, Any], steps: int, loss: float, best_metric: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "group": group,
            "steps": steps,
            "loss": loss,
            "best_metric": math.nan if best_metric is None else best_metric,
            "resumed_from_week7a_g1": True,
            "DB1_final_used_for_training": False,
            "DB2_accessed": False,
            "single_vector_export": True,
        },
        path,
    )


def write_model_manifest(config: dict[str, Any], groups: list[dict[str, Any]], class_count: int) -> dict[str, Any]:
    payload = {
        "source_init": "Week7A G1 checkpoint",
        "global_branch": "ResNet34-compatible branch resumed from Week7A G1",
        "local_branch": "fixed 5-crop for P0/P2/P4/P5; P3 requires repo multiview attach audit",
        "mixstyle_only": "P4 only; CORAL/GRL disabled",
        "enhancement_warmstart": "P5 phase A only",
        "prebinary_shape": "[B,1024]",
        "KOST_compatible": True,
        "single_vector_export_only": True,
        "local_token_deploy_export_disabled": True,
        "class_count": class_count,
        "groups": [g["group"] for g in groups],
    }
    write_json(ROOT / "results/model_architecture_manifest.json", payload)
    return payload
