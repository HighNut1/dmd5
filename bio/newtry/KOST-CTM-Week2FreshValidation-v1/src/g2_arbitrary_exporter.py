"""Frozen G2 OFG multichannel arbitrary-image exporter for Week2B."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from . import ROOT, read_csv_dicts, rel_path, sha256_file, sha256_text, write_json
from .model_resource_resolver import G2_CHECKPOINT, G2_MODEL_DEF, G2_PREPROCESS


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _image_tensor(path: str) -> torch.Tensor:
    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def _prior_tensor(path: str) -> torch.Tensor:
    with np.load(path, allow_pickle=False) as npz:
        ori_sin = torch.from_numpy(np.asarray(npz["ori_sin"], dtype=np.float32)).unsqueeze(0)
        ori_cos = torch.from_numpy(np.asarray(npz["ori_cos"], dtype=np.float32)).unsqueeze(0)
        quality = torch.from_numpy(np.asarray(npz["quality"], dtype=np.float32)).unsqueeze(0)
    return torch.cat([ori_sin, ori_cos, quality], dim=0)


def _load_model(device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    module = _load_module("week2b_g2_model_def", G2_MODEL_DEF)
    payload = torch.load(G2_CHECKPOINT, map_location=device)
    state = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    if not isinstance(state, dict):
        raise ValueError("unsupported G2 checkpoint payload")
    num_classes = int(state["classifier.weight"].shape[0])
    hash_bit = int(state["hash_layer.fc.weight"].shape[0])
    model = module.RGBHashNet(num_classes=num_classes, hash_bit=hash_bit, input_channels=6)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    config = payload.get("config", {}) if isinstance(payload, dict) else {}
    return model, {
        "checkpoint": rel_path(G2_CHECKPOINT),
        "checkpoint_hash": sha256_file(G2_CHECKPOINT),
        "model_definition": rel_path(G2_MODEL_DEF),
        "model_definition_hash": sha256_file(G2_MODEL_DEF),
        "preprocess_source": rel_path(G2_PREPROCESS),
        "preprocess_hash": sha256_file(G2_PREPROCESS),
        "num_classes": num_classes,
        "hash_bit": hash_bit,
        "eval_beta": float(config.get("eval_beta", 31.0)),
        "group": payload.get("group") if isinstance(payload, dict) else "G2_OFG_multichannel",
        "epoch": payload.get("epoch") if isinstance(payload, dict) else None,
    }


def _check_rows(rows: list[dict[str, Any]]) -> None:
    missing_standard = [str(row.get("standard_image_path", "")) for row in rows if not Path(str(row.get("standard_image_path", ""))).exists()]
    missing_prior = [str(row.get("prior_npz_path", "")) for row in rows if not Path(str(row.get("prior_npz_path", ""))).exists()]
    if missing_standard:
        raise FileNotFoundError(f"missing standard images for G2 export, examples: {missing_standard[:3]}")
    if missing_prior:
        raise FileNotFoundError(f"missing OFG prior npz for G2 export, examples: {missing_prior[:3]}")


def export_rows(
    rows: list[dict[str, Any]],
    out_path: Path,
    report_path: Path | None = None,
    *,
    allow_cpu: bool = True,
    batch_size: int = 48,
    export_name: str = "fresh",
) -> dict[str, Any]:
    _check_rows(rows)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif allow_cpu:
        device = torch.device("cpu")
    else:
        raise RuntimeError("CPU export is disabled and CUDA is unavailable")
    model, meta = _load_model(device)
    z_chunks: list[np.ndarray] = []
    soft_chunks: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        images = torch.stack([_image_tensor(str(row["standard_image_path"])) for row in batch_rows], dim=0).to(device)
        priors = torch.stack([_prior_tensor(str(row["prior_npz_path"])) for row in batch_rows], dim=0).to(device)
        with torch.inference_mode():
            z, soft, _logits, _diag = model(images, priors, beta=float(meta["eval_beta"]))
        z_chunks.append(z.detach().cpu().numpy().astype(np.float32))
        soft_chunks.append(soft.detach().cpu().numpy().astype(np.float32))
    z_all = np.concatenate(z_chunks, axis=0) if z_chunks else np.zeros((0, int(meta["hash_bit"])), dtype=np.float32)
    soft_all = np.concatenate(soft_chunks, axis=0) if soft_chunks else np.zeros_like(z_all)
    hard = (z_all >= 0.0).astype(np.int8)
    finger_ids = np.asarray([str(row.get("finger_id", row.get("user_id", ""))) for row in rows], dtype="<U64")
    unique = {finger: idx for idx, finger in enumerate(sorted(set(finger_ids.tolist())))}
    labels = np.asarray([unique[f] for f in finger_ids], dtype=np.int64)
    impression_ids = np.asarray([str(row.get("impression_id", "1")) for row in rows], dtype="<U32")
    image_paths = np.asarray([str(row.get("path", row.get("image_path", row.get("standard_image_path", "")))) for row in rows], dtype="<U512")
    standard_paths = np.asarray([str(row.get("standard_image_path", "")) for row in rows], dtype="<U512")
    prior_paths = np.asarray([str(row.get("prior_npz_path", "")) for row in rows], dtype="<U512")
    splits = np.asarray([str(row.get("split", export_name)) for row in rows], dtype="<U32")
    metadata = [
        json.dumps(
            {
                "standard_image_path": str(row.get("standard_image_path", "")),
                "prior_npz_path": str(row.get("prior_npz_path", "")),
                "original_image_path": str(row.get("original_image_path", row.get("path", ""))),
                "finger_id": str(row.get("finger_id", "")),
                "impression_id": str(row.get("impression_id", "")),
                "split": str(row.get("split", export_name)),
            },
            sort_keys=True,
        )
        for row in rows
    ]
    preprocessing_manifest = {
        "source": rel_path(G2_PREPROCESS),
        "policy": "standard RGB image, ImageNet mean/std, OFG ori_sin/ori_cos/quality prior channels, no augmentation",
        "model": "G2_OFG_multichannel_epoch001",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        prebinary_z=z_all,
        embeddings=z_all,
        soft_binary=soft_all,
        hard_binary=hard,
        labels=labels,
        finger_ids=finger_ids,
        user_ids=finger_ids,
        impression_ids=impression_ids,
        image_paths=image_paths,
        standard_image_paths=standard_paths,
        prior_npz_paths=prior_paths,
        split=splits,
        model_name=np.asarray("G2_OFG_multichannel_epoch001"),
        checkpoint_hash=np.asarray(meta["checkpoint_hash"] or ""),
        preprocessing_manifest=np.asarray(json.dumps(preprocessing_manifest, sort_keys=True)),
        metadata_json=np.asarray(metadata, dtype="<U2048"),
    )
    report = {
        "status": "completed",
        "export_name": export_name,
        "npz_path": rel_path(out_path),
        "npz_sha256": sha256_file(out_path),
        "image_count": len(rows),
        "embedding_dim": int(z_all.shape[1]) if z_all.ndim == 2 else 0,
        "checkpoint_hash": meta["checkpoint_hash"],
        "model_config_hash": sha256_text(json.dumps({k: meta[k] for k in ("group", "epoch", "eval_beta")}, sort_keys=True)),
        "preprocess_hash": meta["preprocess_hash"],
        "image_order_hash": sha256_text("\n".join(image_paths.tolist())),
        "standard_order_hash": sha256_text("\n".join(standard_paths.tolist())),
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
    return export_rows(rows, ROOT / "embeddings/fvc2002_db1_g2_embeddings.npz", ROOT / "results/G2_export_report.json", allow_cpu=allow_cpu, export_name="fresh_fvc2002_db1")
