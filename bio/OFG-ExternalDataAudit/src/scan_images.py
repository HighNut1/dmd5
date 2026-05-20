from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .common import ensure_dir, is_image_path, mean, safe_rel, write_csv, write_json


def _hash_file(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def _phash(gray: np.ndarray) -> str:
    resized = cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(resized)
    block = dct[:8, :8].copy()
    values = block.flatten()[1:]
    median = float(np.median(values))
    bits = (block.flatten() > median).astype(np.uint8)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def _pixel_hash(gray: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(gray.shape).encode("ascii"))
    h.update(gray.tobytes())
    return h.hexdigest()


def _quality_stats(gray: np.ndarray) -> dict[str, float]:
    arr = gray.astype(np.float32)
    small = arr
    max_side = max(arr.shape)
    if max_side > 512:
        scale = 512.0 / max_side
        small = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(small, cv2.CV_32F)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    return {
        "intensity_mean": float(np.mean(arr)),
        "intensity_std": float(np.std(arr)),
        "contrast_mean": float(np.mean(np.abs(arr - np.mean(arr)))),
        "contrast_std": float(np.std(arr)),
        "blur_proxy": float(np.var(lap)),
        "ridge_visibility_proxy": float(np.mean(grad_mag)),
    }


def scan_datasets(datasets: list[dict], data_root: Path, cache_dir: Path) -> list[dict]:
    ensure_dir(cache_dir)
    records: list[dict] = []
    for dataset in datasets:
        root = Path(dataset["root_path"])
        image_paths = sorted(path for path in root.rglob("*") if path.is_file() and is_image_path(path))
        for path in image_paths:
            record: dict[str, Any] = {
                "dataset_name": dataset["dataset_name"],
                "dataset_root": str(root),
                "relative_dataset_path": safe_rel(path, root),
                "image_path": str(path),
                "relative_data_path": safe_rel(path, data_root),
                "extension": path.suffix.lower(),
                "file_size_bytes": path.stat().st_size,
                "readable": False,
                "corrupt_reason": "",
                "image_width": "",
                "image_height": "",
                "image_mode": "",
                "sha256": "",
                "md5": "",
                "phash": "",
                "pixel_sha256": "",
            }
            try:
                md5, sha256 = _hash_file(path)
                record["md5"] = md5
                record["sha256"] = sha256
            except Exception as exc:
                record["corrupt_reason"] = f"hash_error:{type(exc).__name__}:{exc}"
            try:
                with Image.open(path) as img:
                    img.load()
                    record["image_width"], record["image_height"] = img.size
                    record["image_mode"] = img.mode
                    gray = np.array(img.convert("L"))
                record["readable"] = True
                record["phash"] = _phash(gray)
                record["pixel_sha256"] = _pixel_hash(gray)
                record.update(_quality_stats(gray))
            except Exception as exc:
                record["readable"] = False
                if not record["corrupt_reason"]:
                    record["corrupt_reason"] = f"image_error:{type(exc).__name__}:{exc}"
            records.append(record)
    write_json(cache_dir / "image_records.json", records)
    return records


def summarize_inventory(datasets: list[dict], records: list[dict]) -> list[dict]:
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_dataset[record["dataset_name"]].append(record)
    rows: list[dict] = []
    for dataset in datasets:
        name = dataset["dataset_name"]
        items = by_dataset.get(name, [])
        readable = [r for r in items if r.get("readable")]
        corrupt = [r for r in items if not r.get("readable")]
        widths = [int(r["image_width"]) for r in readable if r.get("image_width") != ""]
        heights = [int(r["image_height"]) for r in readable if r.get("image_height") != ""]
        modes = Counter(r.get("image_mode", "") for r in readable)
        sizes = Counter(f"{r.get('image_width')}x{r.get('image_height')}" for r in readable)
        path_lows = [str(r["image_path"]).lower() for r in items]
        name_lows = [Path(str(r["image_path"])).name.lower() for r in items]
        contains_train = any("/train/" in p or p.endswith("/train") for p in path_lows)
        contains_test = any("/test/" in p or p.endswith("/test") for p in path_lows)
        aug_tokens = ("aug", "augment", "enhance", "elastic", "rotate", "shift", "_orig")
        contains_aug = any(any(tok in p for tok in aug_tokens) for p in path_lows + name_lows)
        aligned_224 = bool(readable) and all(w == 224 and h == 224 for w, h in zip(widths, heights))
        row = {
            "dataset_name": name,
            "root_path": dataset["root_path"],
            "subdirectories": dataset.get("subdirectories", []),
            "image_count": len(items),
            "file_extensions": Counter(r.get("extension", "") for r in items),
            "readable_image_count": len(readable),
            "corrupt_image_count": len(corrupt),
            "image_mode_distribution": modes,
            "image_size_distribution": dict(sizes.most_common(20)),
            "min_width": min(widths) if widths else "",
            "max_width": max(widths) if widths else "",
            "mean_width": mean(widths),
            "min_height": min(heights) if heights else "",
            "max_height": max(heights) if heights else "",
            "mean_height": mean(heights),
            "whether_images_are_already_aligned_224": aligned_224,
            "whether_contains_train_test_split": contains_train and contains_test,
            "whether_contains_enhance_or_augmented_versions": contains_aug,
            "examples_of_filenames": [Path(r["image_path"]).name for r in items[:10]],
            "examples_of_unreadable_files": [r["image_path"] for r in corrupt[:10]],
            "license_status": dataset.get("license_status", "unknown"),
            "manual_license_check_required": dataset.get("manual_license_check_required", True),
        }
        rows.append(row)
    return rows


def write_inventory_outputs(results_dir: Path, datasets: list[dict], records: list[dict]) -> list[dict]:
    inventory = summarize_inventory(datasets, records)
    discovery_payload = {
        "data_root": str(Path(datasets[0]["root_path"]).parents[1]) if datasets else "",
        "dataset_count": len(datasets),
        "datasets": datasets,
    }
    write_json(results_dir / "dataset_discovery.json", discovery_payload)
    write_csv(results_dir / "dataset_inventory.csv", inventory)
    integrity_fields = [
        "dataset_name",
        "image_path",
        "relative_data_path",
        "extension",
        "file_size_bytes",
        "readable",
        "corrupt_reason",
        "image_width",
        "image_height",
        "image_mode",
        "sha256",
        "md5",
        "phash",
        "pixel_sha256",
        "intensity_mean",
        "intensity_std",
        "contrast_mean",
        "contrast_std",
        "blur_proxy",
        "ridge_visibility_proxy",
    ]
    write_csv(results_dir / "image_integrity_audit.csv", records, integrity_fields)
    return inventory

