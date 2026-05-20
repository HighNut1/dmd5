from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def _bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_ctm_mask(per_bit_quality_target: str | Path | None) -> tuple[dict, list[dict]]:
    path = Path(per_bit_quality_target) if per_bit_quality_target else None
    rows = list(csv.DictReader(path.open("r", encoding="utf-8"))) if path and path.exists() else []
    if not rows:
        raise FileNotFoundError(f"selected bits/per-bit quality target unavailable: {path}")
    selected = np.asarray([int(row["bit_index"]) for row in rows if _bool(row.get("selected_bit"))], dtype=np.int64)
    weights = np.asarray([float(row.get("ctm_weight", 1.0)) for row in rows if _bool(row.get("selected_bit"))], dtype=np.float32)
    q_target = np.zeros(1024, dtype=np.float32)
    for row in rows:
        q_target[int(row["bit_index"])] = float(row.get("q_target", 0.85))
    if selected.size == 0:
        raise ValueError("selected bit mask is empty")
    weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0)
    weights = np.clip(weights, 1e-6, None)
    weights = weights / (weights.mean() + 1e-8)
    mask = {"mask_id": "FinalD4_G768_fixed", "selected_bits": selected, "weights": weights, "q_target": q_target, "mask_source": str(path)}
    audit_rows = [
        {
            "mask_id": mask["mask_id"],
            "mask_source": str(path),
            "selected_bits_available": True,
            "weights_available": len(weights) == len(selected),
            "num_selected_bits": int(len(selected)),
            "selected_bit_min": int(selected.min()),
            "selected_bit_max": int(selected.max()),
            "weight_min": float(weights.min()),
            "weight_max": float(weights.max()),
            "weight_mean": float(weights.mean()),
            "weight_std": float(weights.std()),
            "notes": "Fixed G=768 CTM mask used for light CTM loss and selected-bit evaluation.",
        }
    ]
    return mask, audit_rows

