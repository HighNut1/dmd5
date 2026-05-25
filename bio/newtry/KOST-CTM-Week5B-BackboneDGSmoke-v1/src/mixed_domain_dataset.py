"""Feature-level mixed-domain data utilities for smoke training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, WEEK2, image_order_hash, npz_scalar, read_csv_dicts


@dataclass
class SmokeData:
    db1_z: np.ndarray
    db1_image_paths: np.ndarray
    db1_finger_ids: np.ndarray
    db1_splits: np.ndarray
    current_z: np.ndarray | None
    current_ids: np.ndarray | None
    current_paths: np.ndarray | None
    pairs: dict[str, list[dict[str, str]]]


def _load_current(config: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str | None]:
    for raw in config.get("current_protocol_embedding_candidates", []):
        p = BIO_ROOT / raw
        if not p.exists():
            continue
        try:
            z = np.load(p, allow_pickle=True)
            emb = z["embeddings"] if "embeddings" in z.files else z[z.files[0]]
            if emb.ndim != 2 or emb.shape[1] != 1024:
                continue
            ids = z["user_ids"] if "user_ids" in z.files else z.get("labels")
            paths = z["image_paths"] if "image_paths" in z.files else np.asarray([f"current_{i}" for i in range(len(emb))])
            return emb.astype(np.float32), ids.astype(str), paths.astype(str), str(raw)
        except Exception:
            continue
    return None, None, None, None


def load_smoke_data(config: dict[str, Any]) -> tuple[SmokeData, dict[str, Any]]:
    db1_path = BIO_ROOT / config["db1_g2_embeddings"]
    z = np.load(db1_path, allow_pickle=True)
    db1_z = z["prebinary_z"].astype(np.float32)
    db1_image_paths = z["image_paths"].astype(str)
    db1_finger_ids = z["finger_ids"].astype(str)
    db1_splits = z["split"].astype(str)
    current_z, current_ids, current_paths, current_source = _load_current(config)
    pairs = {
        "calibration": read_csv_dicts(BIO_ROOT / config["db1_pair_tables"]["calibration"]),
        "validation": read_csv_dicts(BIO_ROOT / config["db1_pair_tables"]["validation"]),
        "final_test": read_csv_dicts(BIO_ROOT / config["db1_pair_tables"]["final_test"]),
        "final_allpairs": read_csv_dicts(BIO_ROOT / config["db1_pair_tables"].get("final_allpairs", config["db1_pair_tables"]["final_test"])),
    }
    report = {
        "db1_embeddings_path": config["db1_g2_embeddings"],
        "db1_image_count": int(len(db1_z)),
        "db1_cal_val_images": int(np.isin(db1_splits, ["calibration", "validation"]).sum()),
        "db1_final_images": int((db1_splits == "final").sum()),
        "db1_final_excluded_from_training": True,
        "current_source": current_source,
        "current_images_count": int(len(current_z)) if current_z is not None else 0,
        "current_anchor_available": current_z is not None,
        "DB2_excluded": True,
        "image_order_hash": image_order_hash(db1_image_paths),
        "pair_counts": {k: len(v) for k, v in pairs.items()},
    }
    return SmokeData(db1_z, db1_image_paths, db1_finger_ids, db1_splits, current_z, current_ids, current_paths, pairs), report


def sample_pair_batch(data: SmokeData, split_names: list[str], batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pool: list[dict[str, str]] = []
    for s in split_names:
        pool.extend(data.pairs[s])
    if not pool:
        raise RuntimeError("no pair rows for smoke batch")
    idx = rng.integers(0, len(pool), size=batch_size)
    left = np.asarray([int(pool[i]["left_index"]) for i in idx], dtype=np.int64)
    right = np.asarray([int(pool[i]["right_index"]) for i in idx], dtype=np.int64)
    labels = np.asarray([int(pool[i]["label"]) for i in idx], dtype=np.float32)
    return left, right, labels
