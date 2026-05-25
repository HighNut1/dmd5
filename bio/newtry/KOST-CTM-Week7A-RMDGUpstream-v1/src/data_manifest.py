"""Build Week7A train/export manifests."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, WEEK2, project_path, read_csv_dicts, write_json
from . import db1_inner_split


def _current_split(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = project_path(config["paths"]["current_train_manifest"])
    rows0 = []
    limit = int(config.get("data", {}).get("max_current_images", 0) or 0)
    for row in read_csv_dicts(manifest):
        img = Path(row.get("standard_image_path") or row.get("original_image_path", ""))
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
    n_val = max(1, int(round(len(fingers) * float(config.get("data", {}).get("current_inner_val_fraction", 0.2)))))
    val_fingers = set(fingers[:n_val])
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for row in rows0:
        item = dict(row)
        if row["finger_key"] in val_fingers:
            item["split"] = "current_inner_val"
            val.append(item)
        else:
            item["split"] = "current_train"
            train.append(item)
    summary = {
        "current_inner_val_fingers": len(val_fingers),
        "current_train_fingers": len(fingers) - len(val_fingers),
        "current_inner_val_count": len(val),
        "current_train_count": len(train),
        "finger_disjoint": True,
    }
    return train, val, summary


def _db1_rows(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    split = db1_inner_split.build(
        seed=int(config.get("data", {}).get("db1_split_seed", 20260523)),
        val_fraction=float(config.get("data", {}).get("db1_inner_val_fraction", 0.3)),
    )
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for row in split["rows"]:
        item = {
            "path": str(BIO_ROOT / row["path"]),
            "rel_path": row["path"],
            "finger_key": "db1::" + row["finger_id"],
            "finger_id": row["finger_id"],
            "impression_id": row["impression_id"],
            "source": "db1",
            "domain": 1,
            "split": row["inner_split"],
        }
        (val if row["inner_split"] == "db1_inner_val" else train).append(item)
    final: list[dict[str, Any]] = []
    for row in read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv"):
        if row["split"] == "final":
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
    return train, val, final, split["summary"]


def run(config: dict[str, Any]) -> dict[str, Any]:
    current_train, current_val, current_summary = _current_split(config)
    db1_train, db1_val, db1_final, db1_summary = _db1_rows(config)
    train_rows = current_train + db1_train
    label_keys = sorted({r["finger_key"] for r in train_rows})
    label_map = {k: i for i, k in enumerate(label_keys)}
    for rows in [train_rows, current_val, db1_val]:
        for row in rows:
            row["label"] = label_map.get(row["finger_key"], -1)
    order_hash = hashlib.sha256("\n".join(r["rel_path"] for r in train_rows + current_val + db1_val).encode()).hexdigest()
    payload = {
        "current_train_count": len(current_train),
        "current_inner_val_count": len(current_val),
        "db1_inner_train_count": len(db1_train),
        "db1_inner_val_count": len(db1_val),
        "db1_final_diagnostic_count": len(db1_final),
        "DB1_final_excluded_from_training": True,
        "DB2_excluded": True,
        "DB2_accessed": False,
        "seed": int(config.get("seed", 20260523)),
        "finger_disjoint": True,
        "current_split_summary": current_summary,
        "db1_inner_split_summary": db1_summary,
        "class_count": len(label_map),
        "class_finger_mapping": label_map,
        "image_order_hash": order_hash,
        "augmentation_policy": "RMDG fixed fingerprint augment: contrast/blur/affine/noise, no DB1 final, no DB2",
        "train_rows": train_rows,
        "current_inner_val_rows": current_val,
        "db1_inner_val_rows": db1_val,
        "db1_final_diagnostic_rows": db1_final,
        "source_counts_train": dict(Counter(r["source"] for r in train_rows)),
    }
    write_json(ROOT / "results/week7a_data_manifest.json", payload)
    return payload

