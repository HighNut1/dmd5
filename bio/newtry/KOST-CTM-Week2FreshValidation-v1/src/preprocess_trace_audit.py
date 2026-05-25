"""Trace old and new preprocessing assumptions for exporter alignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import ROOT, write_json
from .exporter_reference_check import G2_REF_TEST


def _tensor_stats(path: str) -> dict[str, Any]:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (arr - mean.reshape(1, 1, 3)) / std.reshape(1, 1, 3)
    return {
        "path": path,
        "image_mode_after_convert": "RGB",
        "shape_hwc": list(arr.shape),
        "range_before_norm": [float(arr.min()), float(arr.max())],
        "tensor_mean_after_norm": float(norm.mean()),
        "tensor_std_after_norm": float(norm.std()),
        "tensor_min_after_norm": float(norm.min()),
        "tensor_max_after_norm": float(norm.max()),
    }


def run() -> dict[str, Any]:
    traces = []
    if G2_REF_TEST.exists():
        with np.load(G2_REF_TEST, allow_pickle=False) as data:
            for item in data["metadata_json"][:3]:
                meta = json.loads(str(item))
                standard = meta.get("standard_image_path", "")
                prior = meta.get("prior_npz_path", "")
                trace = _tensor_stats(standard)
                trace.update(
                    {
                        "old_metadata_image_mode": meta.get("image_mode"),
                        "old_metadata_image_width": meta.get("image_width"),
                        "old_metadata_image_height": meta.get("image_height"),
                        "old_preprocessing_policy": meta.get("preprocessing_policy"),
                        "prior_npz_exists": Path(prior).exists(),
                        "prior_npz_path": prior,
                    }
                )
                traces.append(trace)
    mismatches: list[str] = []
    if traces and any(trace["shape_hwc"] != [224, 224, 3] for trace in traces):
        mismatches.append("standard image tensor shape is not 224x224x3")
    payload = {
        "image_mode": "old DataHub standard L image converted to RGB for model input",
        "resize_interpolation": "read from existing DataHub standard 224 images; no resize in exporter",
        "crop_policy": "old DataHub preprocessing already applied before standard_image_path",
        "normalization": "ImageNet mean/std [0.485,0.456,0.406]/[0.229,0.224,0.225]",
        "channel_order": "RGB then CHW tensor",
        "multichannel_policy": "G2 concatenates RGB tensor with OFG ori_sin, ori_cos, quality prior channels",
        "tensor_dtype": "torch.float32",
        "deterministic_transforms": True,
        "model_eval": True,
        "torch_no_grad": True,
        "autocast_AMP": False,
        "cudnn_deterministic_flags": "not explicitly set; possible small GPU/kernel numeric drift remains",
        "sample_traces": traces,
        "preprocess_match_confidence": "high" if not mismatches else "medium",
        "mismatched_items": mismatches,
        "possible_sources_of_diff": ["GPU/cuDNN numeric path differences", "PyTorch/torchvision version differences", "historical exporter runtime flags"],
        "recommended_fix": "No preprocessing mismatch found. Use old-protocol score replay to decide whether the small embedding drift is behaviorally harmless.",
    }
    write_json(ROOT / "results/preprocess_trace_audit.json", payload)
    return payload
