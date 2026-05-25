"""Frozen H1 arbitrary-image exporter for Week2B."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from . import BIO_ROOT, ROOT, read_csv_dicts, rel_path, sha256_file, sha256_text, write_json
from .model_resource_resolver import H1_CHECKPOINT, H1_MODEL_DEF, H1_PREPROCESS


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        if payload and all(torch.is_tensor(item) for item in payload.values()):
            return payload
    raise ValueError("unsupported H1 checkpoint payload")


def _image_tensor(path: str) -> torch.Tensor:
    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def _load_model(device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    module = _load_module("week2b_h1_model_def", H1_MODEL_DEF)
    payload = torch.load(H1_CHECKPOINT, map_location=device)
    state = _state_dict(payload)
    num_classes = int(payload.get("checkpoint_num_classes", state["classifier.weight"].shape[0])) if isinstance(payload, dict) else int(state["classifier.weight"].shape[0])
    hash_bit = int(state["hash_layer.fc.weight"].shape[0])
    with contextlib.redirect_stdout(io.StringIO()):
        model = module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, {
        "checkpoint": rel_path(H1_CHECKPOINT),
        "checkpoint_hash": sha256_file(H1_CHECKPOINT),
        "model_definition": rel_path(H1_MODEL_DEF),
        "model_definition_hash": sha256_file(H1_MODEL_DEF),
        "preprocess_source": rel_path(H1_PREPROCESS),
        "preprocess_hash": sha256_file(H1_PREPROCESS),
        "num_classes": num_classes,
        "hash_bit": hash_bit,
    }


def _prebinary(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    return model.hash_layer.fc(features)


def export_rows(
    rows: list[dict[str, Any]],
    out_path: Path,
    report_path: Path | None = None,
    *,
    allow_cpu: bool = True,
    batch_size: int = 64,
    export_name: str = "fresh",
) -> dict[str, Any]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif allow_cpu:
        device = torch.device("cpu")
    else:
        raise RuntimeError("CPU export is disabled and CUDA is unavailable")
    model, meta = _load_model(device)
    z_chunks: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        images = torch.stack([_image_tensor(str(row.get("standard_image_path") or row.get("image_load_path") or row.get("path"))) for row in batch_rows], dim=0)
        images = images.to(device)
        with torch.inference_mode():
            z = _prebinary(model, images).detach().cpu().numpy().astype(np.float32)
        z_chunks.append(z)
    z_all = np.concatenate(z_chunks, axis=0) if z_chunks else np.zeros((0, int(meta["hash_bit"])), dtype=np.float32)
    hard = (z_all >= 0.0).astype(np.int8)
    finger_ids = np.asarray([str(row.get("finger_id", row.get("user_id", ""))) for row in rows], dtype="<U64")
    unique = {finger: idx for idx, finger in enumerate(sorted(set(finger_ids.tolist())))}
    labels = np.asarray([unique[f] for f in finger_ids], dtype=np.int64)
    impression_ids = np.asarray([str(row.get("impression_id", "1")) for row in rows], dtype="<U32")
    image_paths = np.asarray([str(row.get("path", row.get("image_path", row.get("standard_image_path", "")))) for row in rows], dtype="<U512")
    standard_paths = np.asarray([str(row.get("standard_image_path", row.get("image_load_path", ""))) for row in rows], dtype="<U512")
    splits = np.asarray([str(row.get("split", export_name)) for row in rows], dtype="<U32")
    preprocessing_manifest = {
        "source": rel_path(H1_PREPROCESS),
        "policy": "standard RGB image, ImageNet mean/std, no augmentation",
        "model": "H1_datahub_score_soft_step6",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        prebinary_z=z_all,
        embeddings=z_all,
        hard_binary=hard,
        labels=labels,
        finger_ids=finger_ids,
        user_ids=finger_ids,
        impression_ids=impression_ids,
        image_paths=image_paths,
        standard_image_paths=standard_paths,
        split=splits,
        model_name=np.asarray("H1_datahub_score_soft_step6"),
        checkpoint_hash=np.asarray(meta["checkpoint_hash"] or ""),
        preprocessing_manifest=np.asarray(json.dumps(preprocessing_manifest, sort_keys=True)),
    )
    report = {
        "status": "completed",
        "export_name": export_name,
        "npz_path": rel_path(out_path),
        "npz_sha256": sha256_file(out_path),
        "image_count": len(rows),
        "embedding_dim": int(z_all.shape[1]) if z_all.ndim == 2 else 0,
        "checkpoint_hash": meta["checkpoint_hash"],
        "preprocess_hash": meta["preprocess_hash"],
        "image_order_hash": sha256_text("\n".join(image_paths.tolist())),
        "device": str(device),
        "training_run": False,
        "old_embeddings_overwritten": False,
        **meta,
    }
    if report_path:
        write_json(report_path, report)
    return report


def run(allow_cpu: bool = True) -> dict[str, Any]:
    rows = read_csv_dicts(ROOT / "cache/fresh_fvc2002_db1_datahub_manifest.csv")
    return export_rows(rows, ROOT / "embeddings/fvc2002_db1_h1_embeddings.npz", ROOT / "results/H1_export_report.json", allow_cpu=allow_cpu, export_name="fresh_fvc2002_db1")
