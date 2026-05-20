from __future__ import annotations

import torch
import torch.nn as nn


def set_bn_eval(module: nn.Module) -> None:
    for sub in module.modules():
        if isinstance(sub, nn.modules.batchnorm._BatchNorm):
            sub.eval()


def set_trainable_scope(model: nn.Module, arcface_module: nn.Module | None, *, train_layer4: bool = True) -> dict:
    for param in model.parameters():
        param.requires_grad = False
    parts: list[str] = []
    if train_layer4 and hasattr(model.base_model, "backbone") and len(model.base_model.backbone) >= 8:
        for param in model.base_model.backbone[7].parameters():
            param.requires_grad = True
        parts.append("backbone.layer4")
    if hasattr(model.base_model, "hash_layer"):
        for param in model.base_model.hash_layer.fc.parameters():
            param.requires_grad = True
        parts.append("hash_layer.fc")
    if hasattr(model.base_model, "classifier"):
        for param in model.base_model.classifier.parameters():
            param.requires_grad = True
        parts.append("classifier")
    if arcface_module is not None:
        for param in arcface_module.parameters():
            param.requires_grad = True
        parts.append("arcface_head")
    set_bn_eval(model.base_model)
    return {
        "scope": "layer4 + hash/binary head + classifier/arcface head" if "backbone.layer4" in parts else "hash/binary head + classifier/arcface head",
        "trainable_parts": parts,
        "num_trainable_params": int(sum(p.numel() for p in list(model.parameters()) + ([] if arcface_module is None else list(arcface_module.parameters())) if p.requires_grad)),
        "layer4_skipped": "backbone.layer4" not in parts,
    }


def make_optimizer(model: nn.Module, arcface_module: nn.Module | None, config: dict) -> torch.optim.Optimizer:
    groups = []
    if hasattr(model.base_model, "backbone") and len(model.base_model.backbone) >= 8:
        params = [p for p in model.base_model.backbone[7].parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(config.get("layer4_lr", 1e-6))})
    if hasattr(model.base_model, "hash_layer"):
        params = [p for p in model.base_model.hash_layer.fc.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(config.get("hash_head_lr", 5e-6))})
    if hasattr(model.base_model, "classifier"):
        params = [p for p in model.base_model.classifier.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(config.get("classifier_lr", 1e-6))})
    if arcface_module is not None:
        params = [p for p in arcface_module.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(config.get("arcface_head_lr", 5e-6))})
    return torch.optim.AdamW(groups, weight_decay=float(config.get("weight_decay", 1e-5)))


def grad_norm(parameters) -> float:
    vals = []
    for param in parameters:
        if param.grad is not None:
            vals.append(float(param.grad.detach().norm().cpu()))
    if not vals:
        return 0.0
    import numpy as np

    return float(np.sqrt(np.sum(np.square(vals))))
