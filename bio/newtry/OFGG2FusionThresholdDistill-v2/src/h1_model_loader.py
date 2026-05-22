from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from . import BIO_ROOT


MODEL_FILE = BIO_ROOT / "models/backbone/resnet34/model.py"
H1_CHECKPOINT = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/checkpoints/H1_datahub_score_soft_step6.pth"


def load_module(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        if payload and all(torch.is_tensor(item) for item in payload.values()):
            return payload
    raise ValueError("unsupported checkpoint payload")


def load_h1_model(checkpoint_path: Path | None = None, device: torch.device | str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    checkpoint_path = Path(checkpoint_path or H1_CHECKPOINT)
    device = torch.device(device)
    model_module = load_module("v2_h1_hash_model", MODEL_FILE)
    payload = torch.load(checkpoint_path, map_location=device)
    state = checkpoint_state_dict(payload)
    num_classes = int(payload.get("checkpoint_num_classes", state["classifier.weight"].shape[0])) if isinstance(payload, dict) else int(state["classifier.weight"].shape[0])
    hash_bit = int(state["hash_layer.fc.weight"].shape[0])
    model = model_module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device)
    meta = {
        "model_loaded": True,
        "checkpoint_path": str(checkpoint_path),
        "num_classes": num_classes,
        "hash_bit": hash_bit,
        "stage": payload.get("stage") if isinstance(payload, dict) else None,
        "global_step": payload.get("global_step") if isinstance(payload, dict) else None,
    }
    return model, meta


def freeze_batchnorm(model: nn.Module, *, affine_trainable: bool = False) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = bool(affine_trainable)


def configure_trainable(model: nn.Module, scope: str) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    normalized = "head_only" if scope == "head" else str(scope)
    if normalized == "head_only":
        modules = [model.hash_layer, model.classifier]
    elif normalized == "layer4_head":
        modules = [model.hash_layer, model.classifier]
        for name, parameter in model.backbone.named_parameters():
            if str(name).startswith("7."):
                parameter.requires_grad = True
    elif normalized == "residual_adapter":
        modules = [model.hash_layer, model.classifier]
    else:
        raise ValueError(f"unknown trainable scope: {scope}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    freeze_batchnorm(model, affine_trainable=False)
    return {
        "trainable_scope": normalized,
        "residual_adapter_supported": False,
        "num_total_params": int(sum(parameter.numel() for parameter in model.parameters())),
        "num_trainable_params": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
    }


def prebinary_z(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    return model.hash_layer.fc(features)


def student_pair_distance(z: torch.Tensor, pair_left: torch.Tensor, pair_right: torch.Tensor) -> torch.Tensor:
    soft = torch.tanh(z)
    left = soft.index_select(0, pair_left.to(z.device))
    right = soft.index_select(0, pair_right.to(z.device))
    return torch.mean((1.0 - left * right) * 0.5, dim=1)

