from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT


PAIR_TABLES = {
    "calibration": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_calibration.csv",
    "validation": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_validation.csv",
    "final_test": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_final_test.csv",
}


def read_pair_table(split: str) -> dict[str, Any]:
    path = PAIR_TABLES[str(split)]
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "split": str(split),
        "path": str(path),
        "pair_id": [str(row["pair_id"]) for row in rows],
        "left": np.asarray([int(row["left_index"]) for row in rows], dtype=np.int64),
        "right": np.asarray([int(row["right_index"]) for row in rows], dtype=np.int64),
        "label": np.asarray([int(row["label"]) for row in rows], dtype=np.int8),
        "enroll_id": [str(row.get("left_path", row.get("enroll_id", ""))) for row in rows],
        "probe_id": [str(row.get("right_path", row.get("probe_id", ""))) for row in rows],
        "finger_id_enroll": [str(row.get("left_finger_id", "")) for row in rows],
        "finger_id_probe": [str(row.get("right_finger_id", "")) for row in rows],
    }

