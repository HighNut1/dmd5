from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True


class BranchEncoder(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, image: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        feature = self.base_model.backbone(image)
        feature = feature.view(feature.size(0), -1)
        z = self.base_model.hash_layer.fc(feature)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        logits = self.base_model.classifier(soft) if hasattr(self.base_model, "classifier") else None
        return {
            "feature": feature,
            "z": z,
            "soft": soft,
            "hard": hard,
            "logits": logits,
        }


def load_base_model(aligned_checkpoint: str | Path, bio_root: str | Path) -> tuple[nn.Module, dict]:
    bio_root = Path(bio_root)
    if str(bio_root) not in sys.path:
        sys.path.insert(0, str(bio_root))
    from models.backbone.resnet34.model import FingerprintHashNet

    checkpoint = torch.load(str(aligned_checkpoint), map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    num_classes = int(state["classifier.weight"].shape[0])
    hash_bit = int(state["classifier.weight"].shape[1])
    base = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = base.load_state_dict(state, strict=True)
    audit = {
        "aligned_checkpoint": str(aligned_checkpoint),
        "checkpoint_payload_keys": list(checkpoint.keys()) if isinstance(checkpoint, dict) else [],
        "num_classes": num_classes,
        "hash_bit": hash_bit,
        "feature_dim": 512,
        "backbone_located": hasattr(base, "backbone"),
        "layer4_located": bool(hasattr(base, "backbone") and len(base.backbone) >= 8),
        "layer4_module": "base_model.backbone[7]",
        "hash_head_located": bool(hasattr(base, "hash_layer") and hasattr(base.hash_layer, "fc")),
        "hash_head_module": "base_model.hash_layer.fc",
        "classifier_located": hasattr(base, "classifier"),
        "load_missing_keys": list(missing),
        "load_unexpected_keys": list(unexpected),
        "initialized_from_aligned_checkpoint": True,
        "not_initialized_from_old_experiment_checkpoint": True,
    }
    return base, audit


def load_global_branch(aligned_checkpoint: str | Path, bio_root: str | Path) -> tuple[BranchEncoder, dict]:
    base, audit = load_base_model(aligned_checkpoint, bio_root)
    audit = dict(audit)
    audit["branch"] = "global"
    return BranchEncoder(base), audit

