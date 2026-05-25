"""Build genuine/impostor pair tables from the frozen fresh split."""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any

from . import ROOT, read_csv_dicts, sha256_file, write_csv, write_json


def _pairs_for(rows: list[dict[str, str]], split_name: str, max_pairs: int | None = None) -> list[dict[str, Any]]:
    pairs = []
    for left, right in itertools.combinations(rows, 2):
        same_finger = left["finger_id"] == right["finger_id"]
        if same_finger and left["impression_id"] == right["impression_id"]:
            continue
        pairs.append(
            {
                "pair_id": f"{split_name}_{len(pairs)}",
                "left_index": left["index"],
                "right_index": right["index"],
                "left_path": left["path"],
                "right_path": right["path"],
                "left_finger_id": left["finger_id"],
                "right_finger_id": right["finger_id"],
                "left_impression_id": left["impression_id"],
                "right_impression_id": right["impression_id"],
                "label": 1 if same_finger else 0,
                "split": split_name,
            }
        )
    if max_pairs and len(pairs) > max_pairs:
        rng = random.Random(20260522)
        genuine = [p for p in pairs if p["label"] == 1]
        impostor = [p for p in pairs if p["label"] == 0]
        imp_budget = max(0, max_pairs - len(genuine))
        impostor = rng.sample(impostor, min(imp_budget, len(impostor)))
        pairs = genuine + impostor
        pairs.sort(key=lambda p: p["pair_id"])
    return pairs


def _write(name: str, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    path = ROOT / f"pair_tables/pairs_{name}.csv"
    fields = [
        "pair_id",
        "left_index",
        "right_index",
        "left_path",
        "right_path",
        "left_finger_id",
        "right_finger_id",
        "left_impression_id",
        "right_impression_id",
        "label",
        "split",
    ]
    write_csv(path, pairs, fields)
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "num_genuine": sum(1 for p in pairs if p["label"] == 1),
        "num_impostor": sum(1 for p in pairs if p["label"] == 0),
        "num_pairs": len(pairs),
    }


def run(max_pairs: int | None = None) -> dict[str, Any]:
    rows = read_csv_dicts(ROOT / "results/fresh_split_manifest.csv")
    by_split = {
        "calibration": [r for r in rows if r["split"] == "calibration"],
        "validation": [r for r in rows if r["split"] == "validation"],
        "final_test": [r for r in rows if r["split"] == "final"],
        "final_allpairs": [r for r in rows if r["split"] == "final"],
    }
    report = {}
    for split, split_rows in by_split.items():
        cap = max_pairs if split != "final_allpairs" else None
        report[split] = _write(split, _pairs_for(split_rows, split, cap))
    payload = {
        "pair_tables": report,
        "sampling_policy": "all pairs unless --max-pairs caps deterministic impostor sampling",
        "max_pairs": max_pairs,
        "pair_table_hashes": {k: v["sha256"] for k, v in report.items()},
        "final_test_used_for_threshold": False,
    }
    write_json(ROOT / "results/pair_table_report.json", payload)
    return payload
