"""Build and freeze the fresh split before embedding export or scoring."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from . import ROOT, SPLIT_SEED, read_csv_dicts, sha256_text, write_csv, write_json


def run() -> dict[str, Any]:
    rows = read_csv_dicts(ROOT / "results/fresh_image_manifest.csv")
    fingers = sorted(set(row["finger_id"] for row in rows), key=lambda x: int(x) if x.isdigit() else x)
    rng = random.Random(SPLIT_SEED)
    shuffled = fingers[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n >= 10:
        n_cal = max(1, round(n * 0.30))
        n_val = max(1, round(n * 0.30))
        calibration = set(shuffled[:n_cal])
        validation = set(shuffled[n_cal : n_cal + n_val])
        final = set(shuffled[n_cal + n_val :])
        policy = "finger-disjoint calibration/validation/final"
        caveat = ""
    else:
        # Fallback is included for completeness; FVC2002_DB1_A should not need it.
        calibration, validation, final = set(), set(), set()
        for row in rows:
            imp = int(row["impression_id"])
            if imp <= 3:
                calibration.add(row["finger_id"])
            elif imp <= 5:
                validation.add(row["finger_id"])
            else:
                final.add(row["finger_id"])
        policy = "impression-disjoint fallback"
        caveat = "Finger count insufficient for finger-disjoint split."
    split_rows = []
    split_counts = Counter()
    for row in rows:
        finger = row["finger_id"]
        if finger in calibration:
            split = "calibration"
        elif finger in validation:
            split = "validation"
        else:
            split = "final"
        out = dict(row)
        out["split"] = split
        split_counts[split] += 1
        split_rows.append(out)
    content = "\n".join(f"{r['path']},{r['finger_id']},{r['impression_id']},{r['split']}" for r in split_rows)
    split_hash = sha256_text(content)
    write_csv(
        ROOT / "results/fresh_split_manifest.csv",
        split_rows,
        ["index", "path", "finger_id", "impression_id", "parser_confidence", "parse_rule", "split"],
    )
    payload = {
        "split_id": "P0_local_unused_fresh_seed20260522",
        "split_seed": SPLIT_SEED,
        "split_policy": policy,
        "split_caveat": caveat,
        "calibration_fingers": sorted(calibration, key=lambda x: int(x) if x.isdigit() else x),
        "validation_fingers": sorted(validation, key=lambda x: int(x) if x.isdigit() else x),
        "final_fingers": sorted(final, key=lambda x: int(x) if x.isdigit() else x),
        "num_images_calibration": split_counts["calibration"],
        "num_images_validation": split_counts["validation"],
        "num_images_final": split_counts["final"],
        "split_hash": split_hash,
        "written_before_embedding_export": True,
        "final_split_used_for_threshold_or_znorm": False,
    }
    write_json(ROOT / "results/fresh_split_manifest.json", payload)
    return payload
