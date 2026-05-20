from __future__ import annotations

import importlib.util
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from safety_utils import read_json


STAGE_ROOT = Path(__file__).resolve().parent
MODEL_FILE = Path("/root/autodl-tmp/cui/bio/models/backbone/resnet34/model.py")
STAGEB_MODEL_LOADER_FILE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/model_loader.py")
LOADER_ALIGN_MODEL_LOADER_FILE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_loader_align/model_loader_variants.py")
BEST_ALIGNED_JSON = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_loader_align/results/best_aligned_candidate.json")
LOADER_ALIGN_DECISION_JSON = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_loader_align/results/loader_align_decision_report.json")
BEST_FREEZEBN_JSON = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/results/best_freezebn_candidate.json")
FREEZEBN_DECISION_JSON = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/results/stageB_freezebn_v3_decision_report.json")
RANK_IMP_CHECKPOINT_DIR = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_refine_tail/checkpoints").resolve()
FREEZEBN_CHECKPOINT_DIR = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/checkpoints").resolve()
FORBIDDEN_CHECKPOINT = Path("/root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth").resolve()
REQUIRED_ALIGNED_CHECKPOINT = Path(
    "/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/"
    "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/"
    "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
).resolve()
REQUIRED_TAIL_INIT_CHECKPOINT = Path(
    "/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/checkpoints/Trace_S4_like_batch20.pth"
).resolve()
_LAST_LOAD_INFO: dict[str, Any] = {}


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def read_best_aligned_candidate() -> dict[str, Any]:
    payload = read_json(BEST_ALIGNED_JSON)
    if not bool(payload.get("aligned_candidate_available", False)):
        raise RuntimeError("loader-align did not produce an aligned candidate")
    best_path = Path(str(payload.get("best_checkpoint_path", ""))).resolve()
    if best_path != REQUIRED_ALIGNED_CHECKPOINT:
        raise RuntimeError(f"aligned checkpoint mismatch: {best_path} != {REQUIRED_ALIGNED_CHECKPOINT}")
    return payload


def read_loader_align_decision() -> dict[str, Any]:
    payload = read_json(LOADER_ALIGN_DECISION_JSON)
    flags = payload.get("decision_flags", {})
    if not bool(flags.get("aligned_candidate_available", False)):
        raise RuntimeError("loader-align decision report says aligned candidate unavailable")
    return payload


def read_best_freezebn_candidate() -> dict[str, Any]:
    payload = read_json(BEST_FREEZEBN_JSON)
    best = payload.get("best_candidate") or {}
    best_group = str(payload.get("best_group_name", best.get("group_name", "")))
    best_tag = str(payload.get("best_checkpoint_tag", best.get("checkpoint_tag", "")))
    if best_group != "Trace_S4_like" or best_tag != "batch20":
        raise RuntimeError(
            f"stageB_freezebn_v3 best candidate mismatch: expected Trace_S4_like/batch20, got {best_group}/{best_tag}"
        )
    return payload


def read_freezebn_decision() -> dict[str, Any]:
    payload = read_json(FREEZEBN_DECISION_JSON)
    flags = payload.get("decision_flags", {})
    if not bool(flags.get("tail_ready_candidate_available", False)):
        raise RuntimeError("stageB_freezebn_v3 did not provide a tail-ready candidate")
    return payload


def resolve_allowed_checkpoint_path(checkpoint_path: str | Path | None = None) -> str:
    _ = read_best_aligned_candidate()
    _ = read_best_freezebn_candidate()
    if checkpoint_path is None:
        return str(REQUIRED_TAIL_INIT_CHECKPOINT)
    requested = Path(checkpoint_path).resolve()
    if requested == FORBIDDEN_CHECKPOINT:
        raise RuntimeError("best_hashing_model.pth is forbidden in stageB_refine_tail_v2")
    if requested in {REQUIRED_ALIGNED_CHECKPOINT, REQUIRED_TAIL_INIT_CHECKPOINT}:
        return str(requested)
    if requested.suffix in {".pth", ".pt"} and (
        STAGE_ROOT in requested.parents
        or FREEZEBN_CHECKPOINT_DIR in requested.parents
        or RANK_IMP_CHECKPOINT_DIR in requested.parents
    ):
        return str(requested)
    raise RuntimeError(f"unsupported checkpoint for stageB_refine_tail_v2: {requested}")


def load_original_model_module():
    return _load_module("stageB_refine_tail_v2_original_model", MODEL_FILE)


def _load_stageb_wrapper_checkpoint(checkpoint_path: str | Path, device: torch.device):
    module = _load_module("stageB_refine_tail_v2_stageb_model_loader", STAGEB_MODEL_LOADER_FILE)
    with redirect_stdout(io.StringIO()):
        model, criterion, num_classes = module.build_model_from_checkpoint(checkpoint_path, device=device, pretrained=False)
    info = {
        "loader_name": "stageB_refine_tail_v2_checkpoint_loader",
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "model_class": type(model).__name__,
        "num_classes": int(num_classes),
        "output_dim": int(model.hash_layer.fc.weight.shape[0]),
        "missing_keys": [],
        "unexpected_keys": [],
    }
    return model, criterion, int(num_classes), info


def _load_initial_aligned_checkpoint(checkpoint_path: str | Path, device: torch.device):
    aligned = read_best_aligned_candidate()
    decision = read_loader_align_decision()
    loader_name = str(aligned.get("best_loader_name", "kc_nct_improve_loader"))
    module = _load_module("stageB_refine_tail_v2_loader_align_model_loader", LOADER_ALIGN_MODEL_LOADER_FILE)
    loader_map = {
        "stageB_current_loader": module.load_stageb_current_loader,
        "raw_backbone_loader": module.load_raw_backbone_loader,
        "kc_nct_improve_loader": module.load_kc_nct_improve_loader,
        "state_dict_key_adaptive_loader": module.load_state_dict_key_adaptive_loader,
    }
    if loader_name not in loader_map:
        raise RuntimeError(f"unsupported aligned loader: {loader_name}")
    artifact = loader_map[loader_name](checkpoint_path, device)
    if artifact.model is None or str(artifact.load_status) not in {"ok", "ok_partial"}:
        raise RuntimeError(f"aligned checkpoint load failed via {loader_name}: {artifact.notes}")
    model_module = load_original_model_module()
    criterion = model_module.HashLoss(alpha_2=0.01, alpha_3=0.01)
    info = {
        "loader_name": loader_name,
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "model_class": str(artifact.model_class),
        "num_classes": int(artifact.num_classes or 0),
        "output_dim": int(artifact.output_dim or 0),
        "missing_keys": list(artifact.missing_keys_sample),
        "unexpected_keys": list(artifact.unexpected_keys_sample),
        "load_status": str(artifact.load_status),
        "best_aligned_candidate": aligned,
        "loader_align_decision": decision,
        "extractor_variant": "baseline_prebinary_export",
    }
    return artifact.model.to(device), criterion, int(artifact.num_classes or 0), info


def build_model_from_checkpoint(checkpoint_path: str | Path, *, device: torch.device, pretrained: bool = False):
    _ = pretrained
    resolved = Path(resolve_allowed_checkpoint_path(checkpoint_path)).resolve()
    if resolved == REQUIRED_ALIGNED_CHECKPOINT:
        model, criterion, num_classes, info = _load_initial_aligned_checkpoint(resolved, device)
    else:
        model, criterion, num_classes, info = _load_stageb_wrapper_checkpoint(resolved, device)
    info.setdefault("init_checkpoint_path", str(REQUIRED_TAIL_INIT_CHECKPOINT))
    _LAST_LOAD_INFO.clear()
    _LAST_LOAD_INFO.update(info)
    return model, criterion, num_classes


def build_teacher_from_checkpoint(checkpoint_path: str | Path, *, device: torch.device, pretrained: bool = False):
    model, _, checkpoint_num_classes = build_model_from_checkpoint(checkpoint_path, device=device, pretrained=pretrained)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, checkpoint_num_classes


def get_last_load_info() -> dict[str, Any]:
    return dict(_LAST_LOAD_INFO)


def configure_batchnorm_and_dropout(model: nn.Module, *, affine_trainable: bool) -> dict[str, Any]:
    bn_module_count = 0
    dropout_module_count = 0
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm, nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.eval()
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            dropout_module_count += 1
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            bn_module_count += 1
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = bool(affine_trainable)
    return {
        "bn_module_count": int(bn_module_count),
        "dropout_module_count": int(dropout_module_count),
        "bn_affine_trainable": bool(affine_trainable),
    }


def freeze_batchnorm_and_dropout(model: nn.Module, *, affine_trainable: bool = False) -> dict[str, Any]:
    return configure_batchnorm_and_dropout(model, affine_trainable=bool(affine_trainable))


def set_backbone_frozen(model: nn.Module, freeze_backbone: bool) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = not bool(freeze_backbone)


def apply_freeze_mode(model: nn.Module, *, freeze_mode: str, bn_eval_mode: bool, bn_affine_trainable: bool = False) -> dict[str, Any]:
    freeze_mode = str(freeze_mode)
    if freeze_mode == "freeze_backbone_hashonly":
        set_backbone_frozen(model, True)
    else:
        set_backbone_frozen(model, False)
    for parameter in model.hash_layer.parameters():
        parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    bn_info = {"bn_module_count": 0, "dropout_module_count": 0, "bn_affine_trainable": bool(bn_affine_trainable)}
    if bool(bn_eval_mode):
        bn_info = freeze_batchnorm_and_dropout(model, affine_trainable=bool(bn_affine_trainable))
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
        "trainable_module_names_sample": trainable_modules[:8],
        "freeze_mode": freeze_mode,
        "bn_eval_mode": bool(bn_eval_mode),
        "freeze_bn": bool(bn_eval_mode),
        "aligned_checkpoint_path": str(REQUIRED_ALIGNED_CHECKPOINT),
        "tail_init_checkpoint_path": str(REQUIRED_TAIL_INIT_CHECKPOINT),
        "aligned_loader_name": str(read_best_aligned_candidate().get("best_loader_name", "kc_nct_improve_loader")),
        **bn_info,
    }
