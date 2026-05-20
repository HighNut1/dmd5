from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .embedding_loader import LoadedSource, parse_sample_kind


def _read_manifest(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _kind_counts(paths: np.ndarray, variants: np.ndarray, indices: list[int]) -> dict[str, int]:
    counts = {"orig": 0, "aug": 0, "unknown": 0}
    for idx in indices:
        kind = parse_sample_kind(str(paths[int(idx)]), str(variants[int(idx)]))
        counts[kind if kind in counts else "unknown"] += 1
    return counts


def build_splits(config: dict[str, Any], canonical: LoadedSource) -> dict[str, Any]:
    seed = int(config.get("random_seed", 20260520))
    rng = np.random.default_rng(seed)
    train_manifest = _read_manifest(config["fvc2004_train_manifest"])
    final_manifest = _read_manifest(config["fvc2004_test_manifest"])
    train_ids = sorted({row["global_finger_id"] for row in train_manifest})
    shuffled = np.asarray(train_ids, dtype=object)
    rng.shuffle(shuffled)
    cut = int(round(float(config.get("calibration_fraction", 0.5)) * len(shuffled)))
    calibration_ids = sorted(str(x) for x in shuffled[:cut])
    validation_ids = sorted(str(x) for x in shuffled[cut:])
    final_ids = sorted({row["global_finger_id"] for row in final_manifest})
    train_global = canonical.train.global_finger_ids.astype(str)
    test_global = canonical.test.global_finger_ids.astype(str)
    calibration_set = set(calibration_ids)
    validation_set = set(validation_ids)
    final_set = set(final_ids)
    calibration_indices = [int(i) for i, gid in enumerate(train_global) if gid in calibration_set]
    validation_indices = [int(i) for i, gid in enumerate(train_global) if gid in validation_set]
    final_indices = [int(i) for i, gid in enumerate(test_global) if gid in final_set]
    cv_overlap = sorted(calibration_set.intersection(validation_set))
    train_final_overlap = sorted(set(train_global).intersection(final_set))
    leakage_free = len(cv_overlap) == 0 and len(train_final_overlap) == 0
    root = Path(config["experiment_root"])
    payload = {
        "random_seed": seed,
        "calibration_fraction": float(config.get("calibration_fraction", 0.5)),
        "calibration_finger_ids": calibration_ids,
        "validation_finger_ids": validation_ids,
        "final_test_finger_ids": final_ids,
        "calibration_indices": calibration_indices,
        "validation_indices": validation_indices,
        "final_test_indices": final_indices,
    }
    cal_kinds = _kind_counts(canonical.train.paths, canonical.train.variants, calibration_indices)
    val_kinds = _kind_counts(canonical.train.paths, canonical.train.variants, validation_indices)
    final_kinds = _kind_counts(canonical.test.paths, canonical.test.variants, final_indices)
    rows = [
        {"split": "calibration", "num_rows": len(calibration_indices), "num_fingers": len(calibration_ids), **cal_kinds, "manifest": config["fvc2004_train_manifest"], "random_seed": seed},
        {"split": "validation", "num_rows": len(validation_indices), "num_fingers": len(validation_ids), **val_kinds, "manifest": config["fvc2004_train_manifest"], "random_seed": seed},
        {"split": "final_test", "num_rows": len(final_indices), "num_fingers": len(final_ids), **final_kinds, "manifest": config["fvc2004_test_manifest"], "random_seed": seed},
    ]
    leakage = {
        "calibration_validation_identity_overlap": cv_overlap,
        "train_final_test_identity_overlap": train_final_overlap,
        "final_test_used_for_config_selection": False,
        "leakage_free": bool(leakage_free),
    }
    _write_json(root / "results" / "calibration_split.json", payload)
    _write_csv(root / "results" / "split_summary.csv", rows, ["split", "num_rows", "num_fingers", "orig", "aug", "unknown", "manifest", "random_seed"])
    _write_json(root / "results" / "split_leakage_check.json", leakage)
    payload["leakage_check"] = leakage
    return payload

