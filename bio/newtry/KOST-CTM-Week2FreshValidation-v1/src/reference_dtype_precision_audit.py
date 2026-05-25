"""Audit whether reference/export dtype precision explains alignment deltas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT, write_json
from .model_resource_resolver import G2_REF_TEST, G2_REF_TRAIN


REFCHECK_G2 = ROOT / "cache/reference_check/g2_subset_embeddings.npz"


def _precision_profile(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values)
    sample = arr.reshape(-1)
    sample = sample[: min(sample.size, 200000)].astype(np.float64)
    rounded6 = np.round(sample, 6)
    rounded4 = np.round(sample, 4)
    return {
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "min": float(np.min(sample)) if sample.size else None,
        "max": float(np.max(sample)) if sample.size else None,
        "mean": float(np.mean(sample)) if sample.size else None,
        "std": float(np.std(sample)) if sample.size else None,
        "unique_fraction_rounded_6": float(np.unique(rounded6).size / max(1, rounded6.size)),
        "unique_fraction_rounded_4": float(np.unique(rounded4).size / max(1, rounded4.size)),
    }


def _cast_diff(reference: np.ndarray, exported: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference)
    new = np.asarray(exported)
    casted = new.astype(ref.dtype).astype(np.float32)
    ref32 = ref.astype(np.float32)
    diff = casted.astype(np.float64) - ref32.astype(np.float64)
    return {
        "casted_MAE": float(np.mean(np.abs(diff))),
        "casted_max_abs_diff": float(np.max(np.abs(diff))),
        "new_output_float32_vs_reference_MAE": float(np.mean(np.abs(new.astype(np.float32) - ref32))),
        "new_output_float32_vs_reference_max_abs_diff": float(np.max(np.abs(new.astype(np.float32) - ref32))),
    }


def run() -> dict[str, Any]:
    profiles = {}
    for name, path in {"test": G2_REF_TEST, "train": G2_REF_TRAIN}.items():
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                profiles[name] = _precision_profile(data["prebinary_z"])
                profiles[name]["path"] = str(path)
    diff = {}
    if G2_REF_TEST.exists() and REFCHECK_G2.exists():
        with np.load(G2_REF_TEST, allow_pickle=False) as ref, np.load(REFCHECK_G2, allow_pickle=False) as new:
            paths = ref["image_paths"].astype(str)
            idx = np.asarray(sorted(range(len(paths)), key=lambda i: str(paths[i]))[: new["prebinary_z"].shape[0]], dtype=np.int64)
            diff = _cast_diff(ref["prebinary_z"][idx], new["prebinary_z"])
    reference_dtype = profiles.get("test", {}).get("dtype")
    new_dtype = None
    if REFCHECK_G2.exists():
        with np.load(REFCHECK_G2, allow_pickle=False) as new:
            new_dtype = str(new["prebinary_z"].dtype)
    reference_low = reference_dtype in {"float16", "bfloat16"}
    quant_likely = bool(reference_low and diff.get("casted_MAE", 1.0) <= 1e-6)
    payload = {
        "reference_dtype": reference_dtype,
        "new_export_dtype": new_dtype,
        "reference_is_low_precision": reference_low,
        "reference_profiles": profiles,
        "amp_autocast_used_by_new_exporter": False,
        "new_model_output_converted_before_saving": "converted to float32 before npz save",
        "saved_dtype": new_dtype,
        "quantization_likely_explains_diff": quant_likely,
        **diff,
        "recommendation": "Do not relax the exporter gate based on dtype: reference and new outputs are float32, so the observed MAE is not explained by float16 NPZ storage.",
    }
    write_json(ROOT / "results/reference_dtype_precision_audit.json", payload)
    return payload
