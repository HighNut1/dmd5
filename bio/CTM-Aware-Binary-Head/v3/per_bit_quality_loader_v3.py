from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from load_binary_head_v3_resources import RESULTS_DIR, minmax_normalize, parse_float, read_csv_rows, write_csv


def load_per_bit_quality_target(config: dict[str, Any], ctm_info: dict[str, Any], *, write_output: bool = True) -> dict[str, Any]:
    dim = int(config.get("model", {}).get("hash_dim", 1024))
    rows_out: list[dict[str, Any]] = []
    q_target = np.full(dim, 0.5, dtype=np.float32)
    genuine = np.full(dim, math.nan, dtype=np.float64)
    impostor = np.full(dim, math.nan, dtype=np.float64)
    near_zero = np.full(dim, math.nan, dtype=np.float64)
    source = "unavailable"
    notes = ""
    available = False
    fallback = False

    per_bit_path = Path(str(config.get("inputs", {}).get("stageA_per_bit_quality", {}).get("path", "")))
    if per_bit_path.exists():
        try:
            rows = read_csv_rows(per_bit_path)
            train_rows = [row for row in rows if str(row.get("split", "train")).lower() == "train"]
            by_bit = {int(parse_float(row.get("bit_index"))): row for row in train_rows if not math.isnan(parse_float(row.get("bit_index")))}
            if len(by_bit) >= dim:
                raw = np.zeros(dim, dtype=np.float64)
                for bit_index in range(dim):
                    row = by_bit[bit_index]
                    genuine[bit_index] = parse_float(row.get("genuine_flip_rate"))
                    impostor[bit_index] = parse_float(row.get("impostor_diff_rate"))
                    near_zero[bit_index] = parse_float(row.get("near_zero_ratio_010"))
                    quality_gap = parse_float(row.get("quality_gap"))
                    if math.isnan(quality_gap):
                        quality_gap = impostor[bit_index] - genuine[bit_index]
                    nz = 0.0 if math.isnan(near_zero[bit_index]) else near_zero[bit_index]
                    raw[bit_index] = quality_gap - 0.5 * nz
                q_target = minmax_normalize(raw, fallback=0.5)
                source = str(per_bit_path)
                notes = "q_target=minmax(quality_gap - 0.5*near_zero_ratio_010) from StageA train per-bit quality"
                available = True
            else:
                notes = f"StageA per-bit rows incomplete: {len(by_bit)}"
        except Exception as exc:
            notes = f"StageA per-bit read failed: {type(exc).__name__}: {exc}"

    if not available:
        full_weights = np.asarray(ctm_info.get("full_weights", []), dtype=np.float64)
        if full_weights.size == dim and float(np.nanmax(full_weights)) > 0:
            q_target = minmax_normalize(full_weights, fallback=0.5)
            source = "ctm_weights_fallback"
            notes = (notes + "; " if notes else "") + "fallback to normalized CTM weights"
            available = True
            fallback = True
        else:
            source = "constant_0.5_unavailable"
            notes = (notes + "; " if notes else "") + "per-bit target unavailable; constant 0.5 placeholder"
            fallback = True

    selected = np.zeros(dim, dtype=bool)
    selected_indices = np.asarray(ctm_info.get("selected_indices", []), dtype=np.int64)
    selected = np.zeros(dim, dtype=bool)
    selected[selected_indices[(selected_indices >= 0) & (selected_indices < dim)]] = True
    ctm_weight = np.zeros(dim, dtype=np.float64)
    full_weights = np.asarray(ctm_info.get("full_weights", []), dtype=np.float64)
    if full_weights.size == dim:
        ctm_weight = full_weights

    for bit_index in range(dim):
        rows_out.append(
            {
                "bit_index": int(bit_index),
                "q_target": float(q_target[bit_index]),
                "source": source,
                "genuine_flip_rate": genuine[bit_index],
                "impostor_diff_rate": impostor[bit_index],
                "near_zero_ratio": near_zero[bit_index],
                "ctm_weight": float(ctm_weight[bit_index]),
                "selected_bit": bool(selected[bit_index]),
                "notes": notes,
            }
        )
    if write_output:
        write_csv(
            RESULTS_DIR / "per_bit_quality_target.csv",
            rows_out,
            fieldnames=[
                "bit_index",
                "q_target",
                "source",
                "genuine_flip_rate",
                "impostor_diff_rate",
                "near_zero_ratio",
                "ctm_weight",
                "selected_bit",
                "notes",
            ],
        )
    return {
        "available": bool(available),
        "fallback_used": bool(fallback),
        "q_target": q_target.astype(np.float32, copy=False),
        "genuine_flip_rate": genuine,
        "impostor_diff_rate": impostor,
        "near_zero_ratio": near_zero,
        "source": source,
        "notes": notes,
        "rows": rows_out,
    }
