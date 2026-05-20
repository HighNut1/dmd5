from __future__ import annotations

import importlib.util
import io
import sys
from contextlib import redirect_stdout
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


MODEL_FILE = Path("/root/autodl-tmp/cui/bio/models/backbone/resnet34/model.py")
STAGEB_MODEL_LOADER_FILE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/model_loader.py")
KC_NCT_EXPORT_FILE = Path("/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/embedding/export_embeddings.py")
KC_NCT_ROOT = KC_NCT_EXPORT_FILE.parents[1]
DATA_PROJECT_DIR = Path("/root/autodl-tmp/cui/bio/dataProject")


@dataclass
class LoadedModelArtifact:
    loader_name: str
    checkpoint_path: str
    load_status: str
    model: nn.Module | None
    model_class: str | None
    missing_keys_count: int
    unexpected_keys_count: int
    missing_keys_sample: list[str]
    unexpected_keys_sample: list[str]
    output_dim: int | None
    num_classes: int | None
    notes: list[str]

    def to_record(self) -> dict[str, Any]:
        return {
            "loader_name": self.loader_name,
            "checkpoint_path": self.checkpoint_path,
            "load_status": self.load_status,
            "model_class": self.model_class,
            "missing_keys_count": int(self.missing_keys_count),
            "unexpected_keys_count": int(self.unexpected_keys_count),
            "missing_keys_sample": self.missing_keys_sample,
            "unexpected_keys_sample": self.unexpected_keys_sample,
            "output_dim": self.output_dim,
            "notes": "; ".join(self.notes),
        }


class HashExportWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, hash_layer: nn.Module, classifier: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.hash_layer = hash_layer
        self.classifier = classifier

    def forward(self, images: torch.Tensor, beta: float = 31.0) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        features = features.view(features.size(0), -1)
        z = self.hash_layer.fc(features)
        soft_b = torch.tanh(float(beta) * z)
        logits = self.classifier(soft_b)
        return {
            "features": features,
            "z": z,
            "prebinary": z,
            "soft_b": soft_b,
            "binary_template": torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z)),
            "logits": logits,
        }


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _prepend_sys_path(*items: Path):
    added: list[str] = []
    for item in items:
        text = str(item)
        if text not in sys.path:
            sys.path.insert(0, text)
            added.append(text)
    try:
        yield
    finally:
        for text in added:
            if text in sys.path:
                sys.path.remove(text)


def checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if all(torch.is_tensor(value) for value in payload.values()):
            return payload
        model_candidate = payload.get("model")
        if isinstance(model_candidate, dict):
            return model_candidate
    raise ValueError("unsupported_checkpoint_format")


def _find_tensor_by_suffix(state_dict: dict[str, Any], suffix: str) -> torch.Tensor | None:
    if suffix in state_dict and torch.is_tensor(state_dict[suffix]):
        return state_dict[suffix]
    for key, value in state_dict.items():
        if key.endswith(suffix) and torch.is_tensor(value):
            return value
    return None


def _infer_num_classes(state_dict: dict[str, Any]) -> int:
    weight = _find_tensor_by_suffix(state_dict, "classifier.weight")
    if weight is None:
        raise KeyError("classifier.weight not found")
    return int(weight.shape[0])


def _infer_hash_bit(state_dict: dict[str, Any]) -> int:
    weight = _find_tensor_by_suffix(state_dict, "hash_layer.fc.weight")
    if weight is None:
        raise KeyError("hash_layer.fc.weight not found")
    return int(weight.shape[0])


def _wrap_original_model(model: nn.Module) -> HashExportWrapper:
    return HashExportWrapper(model.backbone, model.hash_layer, model.classifier)


def _artifact_from_exception(loader_name: str, checkpoint_path: str | Path, exc: Exception) -> LoadedModelArtifact:
    return LoadedModelArtifact(
        loader_name=str(loader_name),
        checkpoint_path=str(checkpoint_path),
        load_status="unsupported_checkpoint_format" if "unsupported_checkpoint_format" in str(exc) else "load_failed",
        model=None,
        model_class=None,
        missing_keys_count=0,
        unexpected_keys_count=0,
        missing_keys_sample=[],
        unexpected_keys_sample=[],
        output_dim=None,
        num_classes=None,
        notes=[f"{type(exc).__name__}: {exc}"],
    )


def load_stageb_current_loader(checkpoint_path: str | Path, device: torch.device) -> LoadedModelArtifact:
    loader_name = "stageB_current_loader"
    try:
        module = _load_module("stageb_loader_align_stageb_loader", STAGEB_MODEL_LOADER_FILE)
        with redirect_stdout(io.StringIO()):
            model, _, num_classes = module.build_model_from_checkpoint(checkpoint_path, device=device, pretrained=False)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        output_dim = int(model.hash_layer.fc.weight.shape[0]) if hasattr(model, "hash_layer") else None
        return LoadedModelArtifact(
            loader_name=loader_name,
            checkpoint_path=str(checkpoint_path),
            load_status="ok",
            model=model,
            model_class=type(model).__name__,
            missing_keys_count=0,
            unexpected_keys_count=0,
            missing_keys_sample=[],
            unexpected_keys_sample=[],
            output_dim=output_dim,
            num_classes=int(num_classes),
            notes=["StageB wrapper load succeeded"],
        )
    except Exception as exc:
        return _artifact_from_exception(loader_name, checkpoint_path, exc)


def load_raw_backbone_loader(checkpoint_path: str | Path, device: torch.device) -> LoadedModelArtifact:
    loader_name = "raw_backbone_loader"
    try:
        module = _load_module("stageb_loader_align_raw_model", MODEL_FILE)
        payload = torch.load(Path(checkpoint_path), map_location=device)
        state_dict = checkpoint_state_dict(payload)
        num_classes = _infer_num_classes(state_dict)
        hash_bit = _infer_hash_bit(state_dict)
        with redirect_stdout(io.StringIO()):
            original = module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
        incompatible = original.load_state_dict(state_dict, strict=False)
        wrapped = _wrap_original_model(original).to(device)
        wrapped.eval()
        for parameter in wrapped.parameters():
            parameter.requires_grad_(False)
        return LoadedModelArtifact(
            loader_name=loader_name,
            checkpoint_path=str(checkpoint_path),
            load_status="ok" if not incompatible.missing_keys and not incompatible.unexpected_keys else "ok_partial",
            model=wrapped,
            model_class=type(original).__name__,
            missing_keys_count=len(incompatible.missing_keys),
            unexpected_keys_count=len(incompatible.unexpected_keys),
            missing_keys_sample=[str(item) for item in incompatible.missing_keys[:8]],
            unexpected_keys_sample=[str(item) for item in incompatible.unexpected_keys[:8]],
            output_dim=int(hash_bit),
            num_classes=int(num_classes),
            notes=["Raw backbone FingerprintHashNet loaded directly"],
        )
    except Exception as exc:
        return _artifact_from_exception(loader_name, checkpoint_path, exc)


def load_kc_nct_improve_loader(checkpoint_path: str | Path, device: torch.device) -> LoadedModelArtifact:
    loader_name = "kc_nct_improve_loader"
    try:
        with _prepend_sys_path(KC_NCT_ROOT, DATA_PROJECT_DIR, MODEL_FILE.parent):
            module = _load_module("stageb_loader_align_kc_export", KC_NCT_EXPORT_FILE)
            payload = torch.load(Path(checkpoint_path), map_location=device)
            state_dict = checkpoint_state_dict(payload)
            hash_bit = module._infer_hash_bit(payload)
            num_classes = module._infer_num_classes(payload, fallback=_infer_num_classes(state_dict))
            with redirect_stdout(io.StringIO()):
                original = module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
            incompatible = original.load_state_dict(state_dict, strict=False)
            wrapped = _wrap_original_model(original).to(device)
            wrapped.eval()
            for parameter in wrapped.parameters():
                parameter.requires_grad_(False)
            return LoadedModelArtifact(
                loader_name=loader_name,
                checkpoint_path=str(checkpoint_path),
                load_status="ok" if not incompatible.missing_keys and not incompatible.unexpected_keys else "ok_partial",
                model=wrapped,
                model_class=type(original).__name__,
                missing_keys_count=len(incompatible.missing_keys),
                unexpected_keys_count=len(incompatible.unexpected_keys),
                missing_keys_sample=[str(item) for item in incompatible.missing_keys[:8]],
                unexpected_keys_sample=[str(item) for item in incompatible.unexpected_keys[:8]],
                output_dim=int(hash_bit),
                num_classes=int(num_classes),
                notes=["KC-NCT export-style strict=False loader used"],
            )
    except Exception as exc:
        return _artifact_from_exception(loader_name, checkpoint_path, exc)


def _strip_prefixes(state_dict: dict[str, Any], prefixes: list[str]) -> dict[str, Any]:
    transformed = dict(state_dict)
    for prefix in prefixes:
        next_state: dict[str, Any] = {}
        for key, value in transformed.items():
            next_key = key[len(prefix):] if key.startswith(prefix) else key
            next_state[next_key] = value
        transformed = next_state
    return transformed


def load_state_dict_key_adaptive_loader(checkpoint_path: str | Path, device: torch.device) -> LoadedModelArtifact:
    loader_name = "state_dict_key_adaptive_loader"
    try:
        module = _load_module("stageb_loader_align_adaptive_model", MODEL_FILE)
        payload = torch.load(Path(checkpoint_path), map_location=device)
        state_dict = checkpoint_state_dict(payload)
        prefix_chains = [
            [],
            ["module."],
            ["model."],
            ["net."],
            ["student."],
            ["encoder."],
            ["backbone."],
            ["module.", "model."],
            ["model.", "module."],
            ["student.", "module."],
            ["module.", "encoder."],
            ["encoder.", "module."],
        ]
        best: tuple[int, int, LoadedModelArtifact] | None = None
        for chain in prefix_chains:
            transformed = _strip_prefixes(state_dict, chain)
            try:
                num_classes = _infer_num_classes(transformed)
                hash_bit = _infer_hash_bit(transformed)
            except Exception:
                continue
            with redirect_stdout(io.StringIO()):
                original = module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
            incompatible = original.load_state_dict(transformed, strict=False)
            wrapped = _wrap_original_model(original).to(device)
            wrapped.eval()
            for parameter in wrapped.parameters():
                parameter.requires_grad_(False)
            artifact = LoadedModelArtifact(
                loader_name=loader_name,
                checkpoint_path=str(checkpoint_path),
                load_status="ok" if not incompatible.missing_keys and not incompatible.unexpected_keys else "ok_partial",
                model=wrapped,
                model_class=type(original).__name__,
                missing_keys_count=len(incompatible.missing_keys),
                unexpected_keys_count=len(incompatible.unexpected_keys),
                missing_keys_sample=[str(item) for item in incompatible.missing_keys[:8]],
                unexpected_keys_sample=[str(item) for item in incompatible.unexpected_keys[:8]],
                output_dim=int(hash_bit),
                num_classes=int(num_classes),
                notes=[f"adaptive prefixes={chain or ['<none>']}"],
            )
            score = artifact.missing_keys_count + artifact.unexpected_keys_count
            loaded_keys = sum(1 for value in transformed.values() if torch.is_tensor(value))
            rank = (score, -loaded_keys, artifact)
            if best is None or rank[:2] < best[:2]:
                best = rank
        if best is None:
            raise ValueError("unable to infer compatible state_dict mapping")
        return best[2]
    except Exception as exc:
        return _artifact_from_exception(loader_name, checkpoint_path, exc)


def load_model_variant(loader_name: str, checkpoint_path: str | Path, device: torch.device) -> LoadedModelArtifact:
    if loader_name == "stageB_current_loader":
        return load_stageb_current_loader(checkpoint_path, device)
    if loader_name == "raw_backbone_loader":
        return load_raw_backbone_loader(checkpoint_path, device)
    if loader_name == "kc_nct_improve_loader":
        return load_kc_nct_improve_loader(checkpoint_path, device)
    if loader_name == "state_dict_key_adaptive_loader":
        return load_state_dict_key_adaptive_loader(checkpoint_path, device)
    raise KeyError(f"unknown loader variant: {loader_name}")


def default_loader_names() -> list[str]:
    return [
        "stageB_current_loader",
        "raw_backbone_loader",
        "kc_nct_improve_loader",
        "state_dict_key_adaptive_loader",
    ]
