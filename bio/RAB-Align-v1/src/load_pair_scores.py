from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .reporting import V05_ROOT


PAIR_SCORE_PATH = V05_ROOT / "results" / "pair_level_scores.csv"


def load_pair_scores(path: Path = PAIR_SCORE_PATH) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            out: dict[str, Any] = dict(row)
            for key in ["sample_a_idx", "sample_b_idx", "label", "is_genuine", "final_d4_pred_at_baseline_threshold"]:
                out[key] = int(out[key])
            out["final_d4_score"] = float(out["final_d4_score"])
            for i in range(16):
                out[f"block_{i}_score"] = float(out[f"block_{i}_score"])
            rows.append(out)
    return rows


def rows_to_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    labels = np.asarray([int(r["is_genuine"]) for r in rows], dtype=np.int8)
    return {
        "labels": labels,
        "global": np.asarray([float(r["final_d4_score"]) for r in rows], dtype=np.float32),
        "base_pred": np.asarray([int(r["final_d4_pred_at_baseline_threshold"]) for r in rows], dtype=np.int8),
        "blocks": np.asarray([[float(r[f"block_{i}_score"]) for i in range(16)] for r in rows], dtype=np.float32),
        "finger_a": np.asarray([str(r["finger_a"]) for r in rows]),
        "finger_b": np.asarray([str(r["finger_b"]) for r in rows]),
        "pair_id": np.asarray([str(r["pair_id"]) for r in rows]),
        "sample_a": np.asarray([str(r["sample_a"]) for r in rows]),
        "sample_b": np.asarray([str(r["sample_b"]) for r in rows]),
    }


def unique_sample_paths(rows: list[dict[str, Any]]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        seen[str(row["sample_a"])] = None
        seen[str(row["sample_b"])] = None
    return sorted(seen)


def unique_fingers(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({str(r["finger_a"]) for r in rows} | {str(r["finger_b"]) for r in rows})

