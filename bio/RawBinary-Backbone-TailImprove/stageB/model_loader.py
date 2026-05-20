from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


MODEL_FILE = Path("/root/autodl-tmp/cui/bio/models/backbone/resnet34/model.py")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_original_model_module():
    return _load_module("stageB_original_model", MODEL_FILE)


def checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict):
        return payload
    raise ValueError("unsupported checkpoint payload")


class TailAwareHashWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, hash_layer: nn.Module, classifier: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.hash_layer = hash_layer
        self.classifier = classifier

    def forward(self, images: torch.Tensor, beta: float) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        features = features.view(features.size(0), -1)
        z = self.hash_layer.fc(features)
        soft_b = torch.tanh(float(beta) * z)
        logits = self.classifier(soft_b)
        return {
            "features": features,
            "z": z,
            "soft_b": soft_b,
            "logits": logits,
        }


def infer_checkpoint_num_classes(checkpoint_path: str | Path, device: torch.device | None = None) -> int:
    runtime_device = device or torch.device("cpu")
    payload = torch.load(Path(checkpoint_path), map_location=runtime_device)
    state_dict = checkpoint_state_dict(payload)
    weight = state_dict.get("classifier.weight")
    if weight is None:
        raise KeyError("classifier.weight not found in checkpoint")
    return int(weight.shape[0])


def build_model_from_checkpoint(checkpoint_path: str | Path, *, device: torch.device, pretrained: bool = False) -> tuple[TailAwareHashWrapper, Any, int]:
    model_module = load_original_model_module()
    payload = torch.load(Path(checkpoint_path), map_location=device)
    state_dict = checkpoint_state_dict(payload)
    num_classes = int(state_dict["classifier.weight"].shape[0])
    original = model_module.FingerprintHashNet(num_classes=num_classes, hash_bit=1024, pretrained=bool(pretrained))
    original.load_state_dict(state_dict)
    wrapped = TailAwareHashWrapper(original.backbone, original.hash_layer, original.classifier).to(device)
    criterion = model_module.HashLoss(alpha_2=0.01, alpha_3=0.01)
    return wrapped, criterion, num_classes
