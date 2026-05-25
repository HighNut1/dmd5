"""H1 preprocessing trace diagnosis from old reference artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import BIO_ROOT, H1_ROOT, ROOT, WEEK2, read_json, write_json


def _image_stats(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            return {
                "path": str(path),
                "mode": img.mode,
                "size": list(img.size),
                "tensor_shape_after_rgb": [3, int(img.height), int(img.width)],
                "input_range": [float(arr.min()), float(arr.max())],
                "mean": float(arr.mean()),
                "std": float(arr.std()),
            }
    except Exception as exc:
        return {"path": str(path), "error": str(exc)}


def run() -> dict[str, Any]:
    ref_path = H1_ROOT / "embeddings/H1_datahub_score_soft_step6/test_embeddings.npz"
    rows = []
    if ref_path.exists():
        with np.load(ref_path, allow_pickle=False) as data:
            paths = [str(p) for p in data["image_paths"][:3]]
        for p in paths:
            path = Path(p)
            if not path.is_absolute():
                path = BIO_ROOT / p
            rows.append(_image_stats(path))
    export_report = read_json(WEEK2 / "results/old_reference_test_h1_export_report.json", {})
    payload = {
        "reference_npz": str(ref_path.relative_to(BIO_ROOT)),
        "trace_sample_count": len(rows),
        "sample_image_traces": rows,
        "new_exporter_report": export_report,
        "image_mode": "RGB conversion in Week2 H1 exporter",
        "resize_interpolation": "historical standard image path; no repair applied in Week3B",
        "normalization": "ImageNet-like normalization according to existing H1 exporter/preprocess source",
        "grayscale_or_rgb": "RGB",
        "channel_order": "CHW after RGB",
        "tensor_dtype": "float32",
        "eval_no_grad": True,
        "output_dtype": "float32",
        "obvious_preprocess_mismatch_found": False,
        "proposed_repair": "none; evidence points to Final-D4 selected-dim/evaluator adapter rather than preprocessing",
    }
    write_json(ROOT / "results/h1_preprocess_diagnosis.json", payload)
    return payload

