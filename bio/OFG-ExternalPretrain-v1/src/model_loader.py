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


def torch_load(path: Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def group_architecture(group: str) -> str:
    if group in {"G0_R0_DataHub_Replay", "G1_RGB_External_Pretrain", "G2_RGB_External_Pretrain_FVC2004_Finetune"}:
        return "rgb"
    if group == "G3_OFG_Multichannel_External_Pretrain_FVC2004_Finetune":
        return "ofg_multichannel"
    if group == "G4_OFG_Dualstream_External_Pretrain_FVC2004_Finetune":
        return "ofg_dualstream"
    raise ValueError(f"unknown group: {group}")


def loader_mode_for_group(group: str) -> str:
    return "rgb" if group_architecture(group) == "rgb" else "ofg"


def get_r0_state(config: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    payload = torch_load(Path(config["r0_checkpoint"]), map_location="cpu")
    state = payload.get("model_state_dict", payload)
    info = {
        "checkpoint": config["r0_checkpoint"],
        "checkpoint_keys": list(payload.keys()) if isinstance(payload, dict) else [],
        "hash_bit": int(state["hash_layer.fc.weight"].shape[0]),
        "r0_num_classes": int(state["classifier.weight"].shape[0]),
    }
    return state, info


def _load_r0_into_model(model: nn.Module, architecture: str, state: dict[str, torch.Tensor], load_classifier: bool) -> tuple[list[str], list[str], str]:
    if architecture == "rgb":
        compatible = state if load_classifier else {k: v for k, v in state.items() if not k.startswith("classifier.")}
        load = model.load_state_dict(compatible, strict=load_classifier)
        return list(load.missing_keys), list(load.unexpected_keys), "R0 RGB backbone/hash loaded" + (" with classifier" if load_classifier else "; classifier initialized")
    if architecture == "ofg_multichannel":
        assert isinstance(model, RGBHashNet)
        new_state = model.state_dict()
        for key, value in state.items():
            if key == "backbone.0.weight":
                expanded = torch.zeros_like(new_state[key])
                expanded[:, :3] = value
                expanded[:, 3:] = value.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1) * 0.1
                new_state[key] = expanded
            elif key.startswith("classifier."):
                continue
            elif key in new_state and new_state[key].shape == value.shape:
                new_state[key] = value
        load = model.load_state_dict(new_state, strict=False)
        return list(load.missing_keys), list(load.unexpected_keys), "RGB conv copied; OFG channels initialized from 0.1 * RGB mean; R0 backbone/hash loaded; classifier initialized"
    if architecture == "ofg_dualstream":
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
                    target = replacement + key[len(prefix) :]
                    break
            if target and target in new_state and new_state[target].shape == value.shape:
                new_state[target] = value
        load = model.load_state_dict(new_state, strict=False)
        return list(load.missing_keys), list(load.unexpected_keys), "Image stream/layer1-4/hash initialized from R0; prior branch/gate/alpha and classifier initialized"
    raise ValueError(f"unknown architecture: {architecture}")


def initialize_from_r0(group: str, config: dict[str, Any], num_classes: int, *, load_classifier: bool = False) -> tuple[nn.Module, dict[str, Any]]:
    architecture = group_architecture(group)
    state, info = get_r0_state(config)
    if load_classifier:
        num_classes = info["r0_num_classes"]
    model = create_model(architecture, num_classes=num_classes, hash_bit=info["hash_bit"])
    missing, unexpected, note = _load_r0_into_model(model, architecture, state, load_classifier=load_classifier)
    return model, {
        "group": group,
        "stage": "r0_replay" if load_classifier else "external_pretrain_init",
        "architecture": architecture,
        "num_classes": int(num_classes),
        "hash_bit": info["hash_bit"],
        "loaded_from_r0": True,
        "classifier_loaded": bool(load_classifier),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "special_initialization": note,
    }


def initialize_finetune_from_external(
    group: str,
    config: dict[str, Any],
    external_checkpoint: Path,
    fvc_num_classes: int,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    architecture = group_architecture(group)
    payload = torch_load(external_checkpoint, map_location=device)
    external_state = payload["model_state_dict"]
    hash_bit = int(external_state["hash_layer.fc.weight"].shape[0])
    model = create_model(architecture, num_classes=fvc_num_classes, hash_bit=hash_bit).to(device)
    compatible = {k: v for k, v in external_state.items() if not k.startswith("classifier.")}
    load = model.load_state_dict(compatible, strict=False)
    return model, {
        "group": group,
        "stage": "fvc2004_finetune_init",
        "architecture": architecture,
        "num_classes": int(fvc_num_classes),
        "hash_bit": hash_bit,
        "loaded_from_external_pretrain": True,
        "external_checkpoint": str(external_checkpoint),
        "classifier_loaded": False,
        "missing_keys": list(load.missing_keys),
        "unexpected_keys": list(load.unexpected_keys),
        "special_initialization": "External-pretrained backbone/hash/prior modules loaded; FVC2004 70-class classifier initialized with split-local labels.",
    }


def set_bn_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def freeze_for_stage(model: nn.Module, group: str, stage: str, config: dict[str, Any]) -> dict[str, Any]:
    architecture = group_architecture(group)
    for param in model.parameters():
        param.requires_grad = False

    def thaw(module: nn.Module | None) -> None:
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad = True

    thaw(getattr(model, "classifier", None))
    thaw(getattr(model, "hash_layer", None))
    if bool(config.get("train_layer4", True)):
        if isinstance(model, RGBHashNet):
            thaw(model.backbone[7])
        if hasattr(model, "layer4"):
            thaw(model.layer4)
    if architecture == "ofg_multichannel" and isinstance(model, RGBHashNet):
        thaw(model.backbone[0])
    if architecture == "ofg_dualstream":
        thaw(getattr(model, "prior_stem", None))
        thaw(getattr(model, "gate_conv", None))
        if hasattr(model, "alpha"):
            model.alpha.requires_grad = True

    if bool(config.get("freeze_bn", True)):
        set_bn_eval(model)
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                for param in module.parameters():
                    param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "group": group,
        "stage": stage,
        "architecture": architecture,
        "trainable_parameters": int(trainable),
        "total_parameters": int(total),
        "freeze_bn": bool(config.get("freeze_bn", True)),
        "freeze_layer1_to_layer3": bool(config.get("freeze_layer1_to_layer3", True)),
    }


def optimizer_for_stage(model: nn.Module, group: str, stage: str, config: dict[str, Any]) -> torch.optim.Optimizer:
    architecture = group_architecture(group)
    prefix = "external" if stage == "external_pretrain" else "finetune"
    layer4_params: list[nn.Parameter] = []
    hash_params: list[nn.Parameter] = []
    classifier_params: list[nn.Parameter] = []
    prior_params: list[nn.Parameter] = []

    def add(module: nn.Module | None, bucket: list[nn.Parameter]) -> None:
        if module is None:
            return
        for param in module.parameters():
            if param.requires_grad:
                bucket.append(param)

    add(getattr(model, "hash_layer", None), hash_params)
    add(getattr(model, "classifier", None), classifier_params)
    if isinstance(model, RGBHashNet):
        add(model.backbone[7], layer4_params)
        if architecture == "ofg_multichannel":
            add(model.backbone[0], prior_params)
    if hasattr(model, "layer4"):
        add(model.layer4, layer4_params)
    if architecture == "ofg_dualstream":
        add(getattr(model, "prior_stem", None), prior_params)
        add(getattr(model, "gate_conv", None), prior_params)
        if hasattr(model, "alpha") and model.alpha.requires_grad:
            prior_params.append(model.alpha)

    seen: set[int] = set()
    groups = []
    for params, lr, label in [
        (layer4_params, float(config[f"{prefix}_lr_layer4"]), "layer4"),
        (hash_params, float(config[f"{prefix}_lr_hash_head"]), "hash_head"),
        (classifier_params, float(config[f"{prefix}_lr_classifier"]), "classifier"),
        (prior_params, float(config[f"{prefix}_lr_prior_branch"]), "prior_branch_or_gate"),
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
