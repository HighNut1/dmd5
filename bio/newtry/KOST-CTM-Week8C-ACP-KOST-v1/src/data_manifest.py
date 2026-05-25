"""Finger-disjoint Week8C data manifest."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, WEEK2, assert_no_db2_path, project_path, read_csv_dicts, write_json


def _current_split(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = project_path(config["paths"]["current_train_manifest"])
    rows0 = []
    limit = int(config.get("data", {}).get("max_current_images", 0) or 0)
    for row in read_csv_dicts(manifest):
        img = Path(row.get("standard_image_path") or row.get("original_image_path", ""))
        assert_no_db2_path(img)
        if not img.exists() or row.get("supervised_ready", "True") != "True":
            continue
        rows0.append(
            {
                "path": str(img),
                "rel_path": str(img.relative_to(BIO_ROOT)) if img.is_absolute() and img.is_relative_to(BIO_ROOT) else str(img),
                "finger_key": "current::" + row.get("global_finger_id", row.get("subject_id", "")),
                "finger_id": row.get("global_finger_id", row.get("subject_id", "")),
                "impression_id": row.get("impression_id", ""),
                "source": "current",
                "domain": 0,
            }
        )
        if limit and len(rows0) >= limit:
            break
    fingers = sorted({r["finger_key"] for r in rows0})
    rng = random.Random(int(config.get("data", {}).get("current_split_seed", 20260523)))
    rng.shuffle(fingers)
    n_val = max(1, int(round(len(fingers) * float(config.get("data", {}).get("current_inner_val_fraction", 0.2))))) if fingers else 0
    val_fingers = set(fingers[:n_val])
    train, val = [], []
    for row in rows0:
        item = dict(row)
        if row["finger_key"] in val_fingers:
            item["split"] = "current_inner_val"
            val.append(item)
        else:
            item["split"] = "current_train"
            train.append(item)
    return train, val, {"finger_disjoint": True, "current_train_count": len(train), "current_inner_val_count": len(val)}


def _db1_split(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = [r for r in read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv") if r["split"] in {"calibration", "validation"}]
    fingers = sorted({r["finger_id"] for r in rows})
    rng = random.Random(int(config.get("data", {}).get("db1_split_seed", 20260523)))
    rng.shuffle(fingers)
    n_val = max(1, int(round(len(fingers) * float(config.get("data", {}).get("db1_inner_val_fraction", 0.3))))) if fingers else 0
    val_fingers = set(fingers[:n_val])
    train, val = [], []
    for row in rows:
        assert_no_db2_path(row["path"])
        item = {
            "path": str(BIO_ROOT / row["path"]),
            "rel_path": row["path"],
            "finger_key": "db1::" + row["finger_id"],
            "finger_id": row["finger_id"],
            "impression_id": row["impression_id"],
            "source": "db1",
            "domain": 1,
            "split": "db1_inner_val" if row["finger_id"] in val_fingers else "db1_inner_train",
        }
        (val if item["split"] == "db1_inner_val" else train).append(item)
    final = []
    for row in read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv"):
        if row["split"] == "final":
            assert_no_db2_path(row["path"])
            final.append(
                {
                    "path": str(BIO_ROOT / row["path"]),
                    "rel_path": row["path"],
                    "finger_key": "db1_final::" + row["finger_id"],
                    "finger_id": row["finger_id"],
                    "impression_id": row["impression_id"],
                    "source": "db1_final",
                    "domain": 1,
                    "split": "db1_final_diagnostic",
                    "label": -1,
                }
            )
    summary = {"finger_disjoint": True, "db1_inner_train_count": len(train), "db1_inner_val_count": len(val), "db1_final_diagnostic_count": len(final)}
    return train, val, final, summary


def run(config: dict[str, Any]) -> dict[str, Any]:
    current_train, current_val, current_summary = _current_split(config)
    db1_train, db1_val, db1_final, db1_summary = _db1_split(config)
    train_rows = current_train + db1_train
    label_keys = sorted({r["finger_key"] for r in train_rows})
    label_map = {k: i for i, k in enumerate(label_keys)}
    for rows in [train_rows, current_val, db1_val]:
        for row in rows:
            row["label"] = label_map.get(row["finger_key"], -1)
    order_hash = hashlib.sha256("\n".join(r["rel_path"] for r in train_rows + current_val + db1_val).encode()).hexdigest()
    payload = {
        "train_rows": train_rows,
        "current_inner_val_rows": current_val,
        "db1_inner_val_rows": db1_val,
        "db1_final_diagnostic_rows": db1_final,
        "class_count": len(label_map),
        "class_finger_mapping": label_map,
        "finger_disjoint": True,
        "DB1_final_excluded_from_training": True,
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
        "image_order_hash": order_hash,
        "current_split_summary": current_summary,
        "db1_split_summary": db1_summary,
        "source_counts_train": dict(Counter(r["source"] for r in train_rows)),
    }
    write_json(ROOT / "results/data_manifest.json", payload)
    return payload
