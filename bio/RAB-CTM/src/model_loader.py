from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tv_models

from .reporting import BIO_ROOT


def load_checkpoint_state(path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu")
    if isinstance(payload, dict):
        return payload.get("model_state_dict") or payload.get("state_dict") or payload
    raise TypeError(f"unsupported checkpoint payload type: {type(payload)}")


class ResNet34ConvBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        resnet = tv_models.resnet34(weights=None)
        self.conv = nn.Sequential(*list(resnet.children())[:-2])
        self.out_channels = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def load_resnet34_conv_from_fingerprint_checkpoint(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> ResNet34ConvBackbone:
    model = ResNet34ConvBackbone()
    state = load_checkpoint_state(checkpoint_path)
    conv_state = {}
    own = model.state_dict()
    for key, value in state.items():
        if key.startswith("backbone."):
            new_key = "conv." + key[len("backbone.") :]
            if new_key in own and tuple(own[new_key].shape) == tuple(value.shape):
                conv_state[new_key] = value
    missing, unexpected = model.load_state_dict(conv_state, strict=False)
    model.load_audit = {
        "checkpoint": str(checkpoint_path),
        "loaded_keys": int(len(conv_state)),
        "missing_keys": list(missing)[:20],
        "unexpected_keys": list(unexpected)[:20],
    }
    model.to(device)
    model.eval()
    return model


def import_legacy_fingerprint_hashnet() -> Any:
    model_dir = BIO_ROOT / "models" / "backbone" / "resnet34"
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from model import FingerprintHashNet  # type: ignore

    return FingerprintHashNet


def load_legacy_hashnet(checkpoint_path: str | Path, num_classes: int = 100, device: str | torch.device = "cpu") -> nn.Module:
    FingerprintHashNet = import_legacy_fingerprint_hashnet()
    model = FingerprintHashNet(num_classes=int(num_classes), hash_bit=1024, pretrained=False)
    state = load_checkpoint_state(checkpoint_path)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model

