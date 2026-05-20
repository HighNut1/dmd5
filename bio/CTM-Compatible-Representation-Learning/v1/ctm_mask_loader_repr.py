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
        selected = np.arange(768, dtype=np.int64)
        weights = np.ones(768, dtype=np.float32)
        q_target = np.ones(1024, dtype=np.float32)
        source = "fallback_first_768_bits"
    else:
        selected = np.asarray([int(row["bit_index"]) for row in rows if _bool(row.get("selected_bit"))], dtype=np.int64)
        weights = np.asarray([float(row.get("ctm_weight", 1.0)) for row in rows if _bool(row.get("selected_bit"))], dtype=np.float32)
        q_target = np.zeros(1024, dtype=np.float32)
        for row in rows:
            q_target[int(row["bit_index"])] = float(row.get("q_target", 0.85))
        source = str(path)
    weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0)
    weights = np.clip(weights, 1e-6, None)
    weights = weights / (weights.mean() + 1e-8)
    mask = {"mask_id": "FinalD4_G768_fixed", "selected_bits": selected, "weights": weights, "q_target": q_target, "mask_source": source}
    audit_rows = [
        {
            "mask_id": mask["mask_id"],
            "mask_source": source,
            "selected_bits_available": len(selected) > 0,
            "weights_available": len(weights) == len(selected),
            "num_selected_bits": int(len(selected)),
            "selected_bit_min": int(selected.min()) if len(selected) else "",
            "selected_bit_max": int(selected.max()) if len(selected) else "",
            "weight_min": float(weights.min()) if len(weights) else "",
            "weight_max": float(weights.max()) if len(weights) else "",
            "weight_mean": float(weights.mean()) if len(weights) else "",
            "weight_std": float(weights.std()) if len(weights) else "",
            "notes": "Fixed G=768 CTM mask used only as auxiliary CTM-compatible objective and evaluation probe.",
        }
    ]
    return mask, audit_rows
