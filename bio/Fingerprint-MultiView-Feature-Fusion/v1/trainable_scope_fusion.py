from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def set_bn_eval(module: nn.Module) -> None:
    for sub in module.modules():
        if isinstance(sub, nn.modules.batchnorm._BatchNorm):
            sub.eval()


def _set_branch_scope(branch: nn.Module | None, *, train_layer4: bool, prefix: str, parts: list[str]) -> None:
    if branch is None:
        return
    base = branch.encoder.base_model if hasattr(branch, "encoder") else branch.base_model
    if train_layer4 and hasattr(base, "backbone") and len(base.backbone) >= 8:
        for param in base.backbone[7].parameters():
            param.requires_grad = True
        parts.append(f"{prefix}.backbone.layer4")
    if hasattr(base, "hash_layer"):
        for param in base.hash_layer.fc.parameters():
            param.requires_grad = True
        parts.append(f"{prefix}.hash_layer.fc")
    if hasattr(base, "classifier"):
        for param in base.classifier.parameters():
            param.requires_grad = True
        parts.append(f"{prefix}.classifier")


def set_trainable_scope(
    model: nn.Module,
    arcface_module: nn.Module | None,
    *,
    train_global_layer4: bool = True,
    train_local_layer4: bool = True,
) -> dict:
    for param in model.parameters():
        param.requires_grad = False
    parts: list[str] = []
    _set_branch_scope(model.global_branch, train_layer4=train_global_layer4, prefix="global", parts=parts)
    _set_branch_scope(model.local_branch, train_layer4=train_local_layer4, prefix="local", parts=parts)
    if model.fusion_type != "global":
        for param in model.fusion_head.parameters():
            param.requires_grad = True
        for param in model.fusion_classifier.parameters():
            param.requires_grad = True
        parts.extend(["fusion_head", "fusion_classifier"])
    if arcface_module is not None:
        for param in arcface_module.parameters():
            param.requires_grad = True
        parts.append("arcface_head")
    set_bn_eval(model)
    return {
        "scope": "global layer4/hash + local layer4/hash + fusion head" if model.fusion_type != "global" else "global layer4/hash/classifier",
        "trainable_parts": parts,
        "num_trainable_params": int(sum(p.numel() for p in list(model.parameters()) + ([] if arcface_module is None else list(arcface_module.parameters())) if p.requires_grad)),
        "global_layer4_trainable": any("global.backbone.layer4" == p for p in parts),
        "local_layer4_trainable": any("local.backbone.layer4" == p for p in parts),
        "fusion_head_trainable": "fusion_head" in parts or model.fusion_type == "global",
    }


def _params(module: nn.Module | None) -> list[nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad] if module is not None else []


def make_optimizer(model: nn.Module, arcface_module: nn.Module | None, config: dict) -> torch.optim.Optimizer:
    groups = []
    gbase = model.global_branch.base_model
    if hasattr(gbase, "backbone") and len(gbase.backbone) >= 8:
        params = [p for p in gbase.backbone[7].parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(config.get("global_layer4_lr", config.get("layer4_lr", 1e-6)))})
    if hasattr(gbase, "hash_layer"):
        params = [p for p in gbase.hash_layer.fc.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(config.get("hash_head_lr", 5e-6))})
    if hasattr(gbase, "classifier"):
        params = [p for p in gbase.classifier.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": float(config.get("classifier_lr", 1e-6))})
    if model.local_branch is not None:
        lbase = model.local_branch.encoder.base_model
        if hasattr(lbase, "backbone") and len(lbase.backbone) >= 8:
            params = [p for p in lbase.backbone[7].parameters() if p.requires_grad]
            if params:
                groups.append({"params": params, "lr": float(config.get("local_layer4_lr", 1e-6))})
        if hasattr(lbase, "hash_layer"):
            params = [p for p in lbase.hash_layer.fc.parameters() if p.requires_grad]
            if params:
                groups.append({"params": params, "lr": float(config.get("hash_head_lr", 5e-6))})
        if hasattr(lbase, "classifier"):
            params = [p for p in lbase.classifier.parameters() if p.requires_grad]
            if params:
                groups.append({"params": params, "lr": float(config.get("classifier_lr", 1e-6))})
    if model.fusion_type != "global":
        groups.append({"params": _params(model.fusion_head), "lr": float(config.get("fusion_head_lr", 5e-6))})
        groups.append({"params": _params(model.fusion_classifier), "lr": float(config.get("fusion_head_lr", 5e-6))})
    if arcface_module is not None:
        groups.append({"params": _params(arcface_module), "lr": float(config.get("arcface_head_lr", 5e-6))})
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups, weight_decay=float(config.get("weight_decay", 1e-5)))


def grad_norm(parameters) -> float:
    vals = []
    for param in parameters:
        if param.grad is not None:
            vals.append(float(param.grad.detach().norm().cpu()))
    if not vals:
        return 0.0
    return float(np.sqrt(np.sum(np.square(vals))))


def branch_trainable_parameters(model: nn.Module, branch: str) -> list[nn.Parameter]:
    if branch == "global":
        base = model.global_branch.base_model
        params = []
        if hasattr(base, "backbone") and len(base.backbone) >= 8:
            params.extend(list(base.backbone[7].parameters()))
        if hasattr(base, "hash_layer"):
            params.extend(list(base.hash_layer.fc.parameters()))
        return params
    if branch == "local" and model.local_branch is not None:
        base = model.local_branch.encoder.base_model
        params = []
        if hasattr(base, "backbone") and len(base.backbone) >= 8:
            params.extend(list(base.backbone[7].parameters()))
        if hasattr(base, "hash_layer"):
            params.extend(list(base.hash_layer.fc.parameters()))
        return params
    if branch == "fusion":
        params = list(model.fusion_head.parameters()) + list(model.fusion_classifier.parameters())
        return params
    return []

