"""R0 replay drift guardrails."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from .eval_full1024 import protocol_distances, write_single_row_csv


def evaluate_r0_guardrails(
    embeddings_npz: Path,
    selected_eval_row: Dict[str, Any],
    checkpoint: str,
    output_csv: Path,
    near_zero_threshold: float = 0.05,
) -> Dict[str, Any]:
    with np.load(embeddings_npz, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        user_ids = data["user_ids"].astype(str)
        impression_ids = data["impression_ids"].astype(np.int64)
    bits = embeddings >= 0.0
    signed = bits.astype(np.float32) * 2.0 - 1.0
    bit_balance_per_bit = 1.0 - np.abs(np.mean(signed, axis=0))
    full_genuine, full_impostor = protocol_distances(bits, user_ids, impression_ids)

    row = {
        "source": str(embeddings_npz),
        "checkpoint": checkpoint,
        "bit_balance": float(np.mean(bit_balance_per_bit)),
        "selected_bit_balance": None,
        "selected_bit_balance_source": "not recomputed per dynamic Final-D4 seed; selected distance baseline is recorded instead",
        "near_zero_ratio": float(np.mean(np.abs(embeddings) <= float(near_zero_threshold))),
        "near_zero_threshold": float(near_zero_threshold),
        "full1024_distance_baseline": float(np.mean(full_genuine)) if full_genuine.size else None,
        "full1024_impostor_distance_baseline": float(np.mean(full_impostor)) if full_impostor.size else None,
        "selected_distance_baseline": selected_eval_row.get("genuine_mean"),
        "selected_impostor_distance_baseline": selected_eval_row.get("impostor_mean"),
        "bit_flip_vs_R0": 0.0,
        "selected_bit_flip_vs_R0": 0.0,
    }
    write_single_row_csv(output_csv, row)
    return row
