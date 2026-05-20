from __future__ import annotations

from typing import Any

import numpy as np

from .load_pair_scores import subset_by_finger_a, unique_fingers


def shuffled_fingers(rows: list[dict[str, Any]], seed: int = 20260519) -> list[str]:
    fingers = unique_fingers(rows)
    rng = np.random.default_rng(seed)
    out = fingers[:]
    rng.shuffle(out)
    return out


def outer_folds(rows: list[dict[str, Any]], seed: int = 20260519, n_folds: int = 5) -> list[dict[str, Any]]:
    fingers = shuffled_fingers(rows, seed)
    chunks = [fingers[i::n_folds] for i in range(n_folds)]
    folds: list[dict[str, Any]] = []
    for fold_id, test_users in enumerate(chunks):
        test = set(test_users)
        trainval = [f for f in fingers if f not in test]
        n_cal = max(1, int(round(0.75 * len(trainval))))
        cal = set(trainval[:n_cal])
        val = set(trainval[n_cal:])
        folds.append(
            {
                "fold_id": fold_id,
                "calibration_fingers": sorted(cal),
                "validation_fingers": sorted(val),
                "outer_test_fingers": sorted(test),
                "calibration_rows": subset_by_finger_a(rows, cal),
                "validation_rows": subset_by_finger_a(rows, val),
                "outer_test_rows": subset_by_finger_a(rows, test),
            }
        )
    return folds

