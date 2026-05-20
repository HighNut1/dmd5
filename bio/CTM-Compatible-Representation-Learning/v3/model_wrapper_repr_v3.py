from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class RepresentationModel(nn.Module):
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
            "z_prebinary": z,
            "soft_binary": soft,
            "hard_binary": hard,
            "identity_logits": logits,
        }


def load_real_model(aligned_checkpoint: str | Path, bio_root: str | Path) -> tuple[RepresentationModel, dict]:
    sys.path.insert(0, str(bio_root))
    from models.backbone.resnet34.model import FingerprintHashNet

    checkpoint = torch.load(str(aligned_checkpoint), map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    num_classes = int(state["classifier.weight"].shape[0])
    hash_bit = int(state["classifier.weight"].shape[1])
    base = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = base.load_state_dict(state, strict=True)
    layer4_located = hasattr(base, "backbone") and len(base.backbone) >= 8
    hash_head_located = hasattr(base, "hash_layer") and hasattr(base.hash_layer, "fc")
    audit = {
        "aligned_checkpoint": str(aligned_checkpoint),
        "checkpoint_payload_keys": list(checkpoint.keys()) if isinstance(checkpoint, dict) else [],
        "num_classes": num_classes,
        "hash_bit": hash_bit,
        "feature_dim": 512,
        "backbone_located": hasattr(base, "backbone"),
        "layer4_located": bool(layer4_located),
        "layer4_module": "base_model.backbone[7]" if layer4_located else None,
        "hash_head_located": bool(hash_head_located),
        "hash_head_module": "base_model.hash_layer.fc" if hash_head_located else None,
        "classifier_located": hasattr(base, "classifier"),
        "identity_loss_unavailable": not hasattr(base, "classifier"),
        "classifier_added": False,
        "load_missing_keys": list(missing),
        "load_unexpected_keys": list(unexpected),
        "forward_keys": ["feature", "z_prebinary", "soft_binary", "hard_binary", "identity_logits"],
    }
    return RepresentationModel(base), audit
