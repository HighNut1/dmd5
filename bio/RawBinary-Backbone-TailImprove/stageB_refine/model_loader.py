from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


_SOURCE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/model_loader.py")
_SPEC = importlib.util.spec_from_file_location("stageB_refine_stageb_model_loader", str(_SOURCE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Stage B model loader from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

TailAwareHashWrapper = _MODULE.TailAwareHashWrapper
checkpoint_state_dict = _MODULE.checkpoint_state_dict
infer_checkpoint_num_classes = _MODULE.infer_checkpoint_num_classes
load_original_model_module = _MODULE.load_original_model_module
set_seed = _MODULE.set_seed


def build_model_from_checkpoint(checkpoint_path: str | Path, *, device: torch.device, pretrained: bool = False):
    return _MODULE.build_model_from_checkpoint(checkpoint_path, device=device, pretrained=pretrained)


def build_teacher_from_checkpoint(checkpoint_path: str | Path, *, device: torch.device, pretrained: bool = False):
    model, _, checkpoint_num_classes = build_model_from_checkpoint(checkpoint_path, device=device, pretrained=pretrained)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, checkpoint_num_classes


def freeze_batchnorm_and_dropout(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm, nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.eval()
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = False


def set_backbone_frozen(model: TailAwareHashWrapper, freeze_backbone: bool) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = not bool(freeze_backbone)


def apply_freeze_mode(model: TailAwareHashWrapper, *, freeze_mode: str, bn_eval_mode: bool) -> dict[str, Any]:
    freeze_mode = str(freeze_mode)
    if freeze_mode == "freeze_backbone_hashonly":
        set_backbone_frozen(model, True)
    else:
        set_backbone_frozen(model, False)
    for parameter in model.hash_layer.parameters():
        parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if bool(bn_eval_mode):
        freeze_batchnorm_and_dropout(model)

    total_params = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable_params = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    trainable_modules: list[str] = []
    for module_name, module in (("backbone", model.backbone), ("hash_layer", model.hash_layer), ("classifier", model.classifier)):
        if any(parameter.requires_grad for parameter in module.parameters()):
            trainable_modules.append(module_name)
    return {
        "num_total_params": int(total_params),
        "num_trainable_params": int(trainable_params),
        "trainable_module_names": trainable_modules,
        "freeze_mode": freeze_mode,
        "bn_eval_mode": bool(bn_eval_mode),
    }
