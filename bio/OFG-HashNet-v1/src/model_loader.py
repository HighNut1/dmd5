from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .ofg_models import DualStreamGateHashNet, RGBHashNet, create_model


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def get_r0_state(config: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    payload = torch_load(Path(config["r0_checkpoint"]))
    state = payload.get("model_state_dict", payload)
    info = {
        "checkpoint": config["r0_checkpoint"],
        "checkpoint_keys": list(payload.keys()) if isinstance(payload, dict) else [],
        "hash_bit": int(state["hash_layer.fc.weight"].shape[0]),
        "r0_num_classes": int(state["classifier.weight"].shape[0]),
    }
    return state, info


def initialize_model(group: str, config: dict[str, Any], num_train_classes: int) -> tuple[nn.Module, dict[str, Any]]:
    state, info = get_r0_state(config)
    if group == "G0_R0_replay":
        model = create_model(group, num_classes=info["r0_num_classes"], hash_bit=info["hash_bit"])
        load = model.load_state_dict(state, strict=True)
        audit = {
            "group": group,
            "num_classes": info["r0_num_classes"],
            "hash_bit": info["hash_bit"],
            "loaded_from_r0": True,
            "classifier_loaded": True,
            "missing_keys": list(load.missing_keys),
            "unexpected_keys": list(load.unexpected_keys),
            "special_initialization": "exact R0 replay",
        }
        return model, audit

    model = create_model(group, num_classes=num_train_classes, hash_bit=info["hash_bit"])
    audit = {
        "group": group,
        "num_classes": num_train_classes,
        "hash_bit": info["hash_bit"],
        "loaded_from_r0": True,
        "classifier_loaded": False,
        "missing_keys": [],
        "unexpected_keys": [],
        "special_initialization": "",
    }
    if group == "G1_RGB_train_control":
        compatible = {k: v for k, v in state.items() if not k.startswith("classifier.")}
        load = model.load_state_dict(compatible, strict=False)
        audit["missing_keys"] = list(load.missing_keys)
        audit["unexpected_keys"] = list(load.unexpected_keys)
        audit["special_initialization"] = "R0 backbone/hash loaded; split-local 70-class classifier initialized."
        return model, audit

    if group == "G2_OFG_multichannel":
        new_state = model.state_dict()
        for key, value in state.items():
            if key == "backbone.0.weight":
                old = value
                expanded = torch.zeros_like(new_state[key])
                expanded[:, :3] = old
                expanded[:, 3:] = old.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1) * 0.1
                new_state[key] = expanded
            elif key.startswith("classifier."):
                continue
            elif key in new_state and new_state[key].shape == value.shape:
                new_state[key] = value
        load = model.load_state_dict(new_state, strict=False)
        audit["missing_keys"] = list(load.missing_keys)
        audit["unexpected_keys"] = list(load.unexpected_keys)
        audit["special_initialization"] = "RGB conv weights copied; prior channels initialized from 0.1 * RGB mean; R0 backbone/hash loaded; classifier initialized."
        return model, audit

    if group == "G3_OFG_dualstream_gate":
        assert isinstance(model, DualStreamGateHashNet)
        new_state = model.state_dict()
        mapping = {
            "backbone.0.": "image_conv.",
            "backbone.1.": "image_bn.",
            "backbone.4.": "layer1.",
            "backbone.5.": "layer2.",
            "backbone.6.": "layer3.",
            "backbone.7.": "layer4.",
            "hash_layer.": "hash_layer.",
        }
        for key, value in state.items():
            if key.startswith("classifier."):
                continue
            target = None
            for prefix, replacement in mapping.items():
                if key.startswith(prefix):
                    target = replacement + key[len(prefix):]
                    break
            if target and target in new_state and new_state[target].shape == value.shape:
                new_state[target] = value
        load = model.load_state_dict(new_state, strict=False)
        audit["missing_keys"] = list(load.missing_keys)
        audit["unexpected_keys"] = list(load.unexpected_keys)
        audit["special_initialization"] = "Image stem/layer1-4/hash head initialized from R0; prior branch/gate/alpha and classifier initialized."
        return model, audit

    raise ValueError(f"unknown group: {group}")


def freeze_for_clean_ablation(model: nn.Module, group: str, config: dict[str, Any]) -> dict[str, Any]:
    for param in model.parameters():
        param.requires_grad = False

    def thaw(module: nn.Module | None) -> None:
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad = True

    if hasattr(model, "classifier"):
        thaw(model.classifier)
    if hasattr(model, "hash_layer"):
        thaw(model.hash_layer)

    if bool(config.get("train_layer4", True)):
        if hasattr(model, "backbone") and isinstance(model, RGBHashNet):
            thaw(model.backbone[7])
        if hasattr(model, "layer4"):
            thaw(model.layer4)

    if group == "G2_OFG_multichannel" and isinstance(model, RGBHashNet):
        # The expanded first conv contains the only direct prior-channel fusion weights.
        thaw(model.backbone[0])
    if group == "G3_OFG_dualstream_gate":
        thaw(getattr(model, "prior_stem", None))
        thaw(getattr(model, "gate_conv", None))
        if hasattr(model, "alpha"):
            model.alpha.requires_grad = True

    if bool(config.get("freeze_bn", True)):
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"group": group, "trainable_parameters": int(trainable), "total_parameters": int(total), "freeze_bn": bool(config.get("freeze_bn", True))}


def optimizer_for(model: nn.Module, group: str, config: dict[str, Any]) -> torch.optim.Optimizer:
    layer4_params: list[nn.Parameter] = []
    hash_params: list[nn.Parameter] = []
    new_params: list[nn.Parameter] = []

    def add_params(module: nn.Module | None, bucket: list[nn.Parameter]) -> None:
        if module is None:
            return
        for param in module.parameters():
            if param.requires_grad:
                bucket.append(param)

    if hasattr(model, "hash_layer"):
        add_params(model.hash_layer, hash_params)
    if hasattr(model, "backbone") and isinstance(model, RGBHashNet):
        add_params(model.backbone[7], layer4_params)
        if group == "G2_OFG_multichannel":
            add_params(model.backbone[0], new_params)
    if hasattr(model, "layer4"):
        add_params(model.layer4, layer4_params)
    for name in ["classifier", "prior_stem", "gate_conv"]:
        add_params(getattr(model, name, None), new_params)
    if hasattr(model, "alpha") and model.alpha.requires_grad:
        new_params.append(model.alpha)

    seen: set[int] = set()
    groups = []
    for params, lr, label in [
        (new_params, float(config["lr_new_modules"]), "new_modules"),
        (hash_params, float(config["lr_hash_head"]), "hash_head"),
        (layer4_params, float(config["lr_layer4"]), "layer4"),
    ]:
        unique = []
        for param in params:
            if id(param) not in seen:
                seen.add(id(param))
                unique.append(param)
        if unique:
            groups.append({"params": unique, "lr": lr, "name": label})
    return torch.optim.AdamW(groups, weight_decay=float(config.get("weight_decay", 1e-5)))


def write_initialization_audit(config: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    write_json(Path(config["experiment_root"]) / "results" / "model_initialization_audit.json", rows)

