"""DB1 image and pair metadata loader for Week6A."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, DB1_IMAGE_DIR, ROOT, WEEK2, read_csv_dicts, rel, write_json

IMAGE_RE = re.compile(r"(?P<finger>\d+)_(?P<imp>\d+)\.(bmp|png|jpg|jpeg|tif|tiff)$", re.IGNORECASE)


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        h, w = img.shape[:2]
        return int(w), int(h)
    except Exception:
        return None


def image_inventory(config: dict[str, Any] | None = None, max_images: int | None = None) -> list[dict[str, Any]]:
    cfg = config or {}
    image_dir = Path(cfg.get("paths", {}).get("db1_image_dir", DB1_IMAGE_DIR))
    if not image_dir.is_absolute():
        image_dir = BIO_ROOT / image_dir
    paths = sorted([p for p in image_dir.glob("*") if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}])
    if max_images:
        paths = paths[: int(max_images)]
    items: list[dict[str, Any]] = []
    for idx, path in enumerate(paths):
        m = IMAGE_RE.search(path.name)
        finger = int(m.group("finger")) if m else None
        imp = int(m.group("imp")) if m else None
        items.append(
            {
                "image_index": idx,
                "path": path,
                "rel_path": rel(path),
                "finger_id": finger,
                "impression_id": imp,
            }
        )
    return items


def pair_tables(config: dict[str, Any] | None = None) -> dict[str, list[dict[str, str]]]:
    cfg = config or {}
    week2 = Path(cfg.get("paths", {}).get("week2_root", WEEK2))
    if not week2.is_absolute():
        week2 = BIO_ROOT / week2
    return {
        "calibration": read_csv_dicts(week2 / "pair_tables/pairs_calibration.csv"),
        "validation": read_csv_dicts(week2 / "pair_tables/pairs_validation.csv"),
        "final_test": read_csv_dicts(week2 / "pair_tables/pairs_final_test.csv"),
        "final_allpairs": read_csv_dicts(week2 / "pair_tables/pairs_final_allpairs.csv"),
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    max_images = config.get("_runtime", {}).get("max_images")
    images = image_inventory(config, max_images=max_images)
    pairs = pair_tables(config)

    size_counter: Counter[str] = Counter()
    failures: list[str] = []
    for item in images:
        size = _image_size(item["path"])
        if size is None:
            failures.append(item["rel_path"])
            continue
        size_counter[f"{size[0]}x{size[1]}"] += 1

    impressions_by_finger: dict[int, set[int]] = defaultdict(set)
    for item in images:
        if item["finger_id"] is not None and item["impression_id"] is not None:
            impressions_by_finger[int(item["finger_id"])].add(int(item["impression_id"]))
    impressions = [len(v) for v in impressions_by_finger.values()]

    pair_counts = {split: len(rows) for split, rows in pairs.items()}
    label_counts = {
        split: {
            "genuine": int(sum(1 for r in rows if str(r.get("label")) == "1")),
            "impostor": int(sum(1 for r in rows if str(r.get("label")) == "0")),
        }
        for split, rows in pairs.items()
    }
    payload = {
        "image_count": len(images),
        "finger_count": len(impressions_by_finger),
        "impressions_per_finger_min": int(min(impressions)) if impressions else 0,
        "impressions_per_finger_median": float(np.median(impressions)) if impressions else 0.0,
        "impressions_per_finger_max": int(max(impressions)) if impressions else 0,
        "pair_counts": pair_counts,
        "label_counts": label_counts,
        "image_size_distribution": dict(size_counter),
        "failed_images": failures,
        "DB1_status": "diagnostic_observed_not_fresh",
        "DB2_accessed": False,
        "DB2_evaluated": False,
        "max_images_runtime_limit": max_images,
    }
    write_json(ROOT / "results/db1_image_loader_report.json", payload)
    return payload

