from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .reporting import V05_ROOT, read_csv


PAIR_SCORE_PATH = V05_ROOT / "results" / "pair_level_scores.csv"


def load_pair_scores(path: str | Path | None = None) -> list[dict[str, Any]]:
    target = Path(path) if path else PAIR_SCORE_PATH
    rows = read_csv(target)
    for row in rows:
        row["is_genuine"] = int(row["is_genuine"])
        row["label"] = int(row.get("label", row["is_genuine"]))
        row["final_d4_score"] = float(row["final_d4_score"])
        row["final_d4_pred_at_baseline_threshold"] = int(row["final_d4_pred_at_baseline_threshold"])
        for block in range(16):
            row[f"block_{block}_score"] = float(row[f"block_{block}_score"])
        if "candidate_score" in row:
            row["candidate_score"] = float(row["candidate_score"])
    return rows


def rows_to_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "global": np.asarray([float(row["final_d4_score"]) for row in rows], dtype=np.float32),
        "blocks": np.asarray([[float(row[f"block_{i}_score"]) for i in range(16)] for row in rows], dtype=np.float32),
        "labels": np.asarray([int(row["is_genuine"]) for row in rows], dtype=np.int8),
        "base_pred": np.asarray([int(row["final_d4_pred_at_baseline_threshold"]) for row in rows], dtype=np.int8),
        "finger_a": np.asarray([str(row["finger_a"]) for row in rows]),
        "finger_b": np.asarray([str(row["finger_b"]) for row in rows]),
        "pair_id": np.asarray([str(row["pair_id"]) for row in rows]),
    }


def unique_fingers(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({str(row["finger_a"]) for row in rows} | {str(row["finger_b"]) for row in rows})


def subset_by_finger_a(rows: list[dict[str, Any]], fingers: set[str]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row["finger_a"]) in fingers and str(row["finger_b"]) in fingers]

