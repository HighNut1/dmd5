"""Finger-disjoint DB1 inner split from calibration+validation only."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from . import ROOT, WEEK2, read_csv_dicts, write_json


def build(seed: int = 20260523, val_fraction: float = 0.3) -> dict[str, Any]:
    rows = [r for r in read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv") if r["split"] in {"calibration", "validation"}]
    fingers = sorted({r["finger_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(fingers)
    n_val = max(1, int(round(len(fingers) * val_fraction)))
    val_fingers = set(fingers[:n_val])
    train_fingers = set(fingers[n_val:])
    for row in rows:
        row["inner_split"] = "db1_inner_val" if row["finger_id"] in val_fingers else "db1_inner_train"
    payload = {
        "seed": seed,
        "val_fraction": val_fraction,
        "finger_disjoint": True,
        "db1_inner_train_fingers": sorted(train_fingers),
        "db1_inner_val_fingers": sorted(val_fingers),
        "counts": dict(Counter(r["inner_split"] for r in rows)),
    }
    write_json(ROOT / "results/db1_inner_split_summary.json", payload)
    return {"rows": rows, "summary": payload}

