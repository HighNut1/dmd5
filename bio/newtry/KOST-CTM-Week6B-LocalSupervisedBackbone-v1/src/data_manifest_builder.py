"""Build the allowed Week6B training and export data manifest."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, WEEK2, read_csv_dicts, read_json, rel, write_json


def _current_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    manifest = Path(config["paths"]["current_train_manifest"])
    if not manifest.is_absolute():
        manifest = BIO_ROOT / manifest
    limit = int(config.get("training", {}).get("max_current_images", 0) or 0)
    rows = []
    for row in read_csv_dicts(manifest):
        path = Path(row.get("standard_image_path") or row.get("original_image_path", ""))
        if path.exists() and row.get("supervised_ready", "True") == "True":
            rows.append(
                {
                    "path": str(path),
                    "rel_path": rel(path),
                    "finger_key": "current::" + row.get("global_finger_id", row.get("subject_id", "")),
                    "source": "current",
                    "split": "train",
                    "domain": 0,
                }
            )
        if limit and len(rows) >= limit:
            break
    return rows


def _db1_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv")
    cal_val: list[dict[str, Any]] = []
    final: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for row in rows:
        path = BIO_ROOT / row["path"]
        item = {
            "path": str(path),
            "rel_path": row["path"],
            "finger_key": "db1::" + row["finger_id"],
            "finger_id": row["finger_id"],
            "impression_id": row["impression_id"],
            "source": "db1",
            "split": row["split"],
            "domain": 1,
        }
        all_rows.append(item)
        if row["split"] in {"calibration", "validation"}:
            cal_val.append(item)
        elif row["split"] == "final":
            final.append(item)
    return cal_val, final, all_rows


def run(config: dict[str, Any]) -> dict[str, Any]:
    current = _current_rows(config)
    db1_cal_val, db1_final, db1_all = _db1_rows()
    train_rows = current + db1_cal_val
    unique = sorted({r["finger_key"] for r in train_rows})
    label_map = {k: i for i, k in enumerate(unique)}
    for row in train_rows:
        row["label"] = label_map[row["finger_key"]]
    for row in db1_all:
        row["label"] = label_map.get(row["finger_key"], -1)

    order_hash = hashlib.sha256("\n".join(r["rel_path"] for r in train_rows).encode()).hexdigest()
    source_counts = Counter(r["source"] for r in train_rows)
    split_counts = Counter(r["split"] for r in db1_all)
    payload = {
        "current_image_count": int(source_counts.get("current", 0)),
        "DB1_cal_val_image_count": int(source_counts.get("db1", 0)),
        "DB1_final_image_count": len(db1_final),
        "DB1_final_excluded": True,
        "DB2_excluded": True,
        "DB2_accessed": False,
        "num_train_images": len(train_rows),
        "num_train_classes": len(unique),
        "class_finger_mapping": label_map,
        "image_order_hash": order_hash,
        "augmentation_policy": "fixed light affine/contrast augmentation in image_dataset_builder; no DB1 final; no DB2",
        "db1_split_counts_all_manifest": dict(split_counts),
        "current_data": [r["rel_path"] for r in current[:5]],
        "db1_cal_val_examples": [r["rel_path"] for r in db1_cal_val[:5]],
        "train_rows": train_rows,
        "db1_export_rows": db1_all,
        "current_validation_available": False,
    }
    slim = dict(payload)
    slim["train_rows"] = train_rows
    slim["db1_export_rows"] = db1_all
    write_json(ROOT / "results/week6b_data_manifest.json", slim)
    return payload

