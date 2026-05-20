from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .common import ensure_dir, sha256_file, write_csv


def _foreground_bbox(gray: np.ndarray) -> tuple[int, int, int, int]:
    arr = gray.astype(np.float32)
    if arr.size == 0:
        return (0, 0, gray.shape[1], gray.shape[0])
    local_mean = cv2.blur(arr, (15, 15))
    local_sq = cv2.blur(arr * arr, (15, 15))
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
    threshold = max(4.0, float(np.percentile(local_std, 70)) * 0.35)
    mask = local_std > threshold
    ys, xs = np.where(mask)
    h, w = gray.shape
    if len(xs) < 50 or len(ys) < 50:
        return (0, 0, w, h)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad_x = max(4, int((x1 - x0) * 0.08))
    pad_y = max(4, int((y1 - y0) * 0.08))
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
    if (x1 - x0) * (y1 - y0) < 0.25 * w * h:
        return (0, 0, w, h)
    return (x0, y0, x1, y1)


def standardize_image(row: dict[str, Any], config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    out_path = Path(row["standard_image_path"])
    ensure_dir(out_path.parent)
    size = int(config.get("image_size", 224))
    try:
        with Image.open(row["original_image_path"]) as img:
            img.load()
            gray = np.array(img.convert("L"))
    except Exception as exc:
        return row, {
            "dataset_name": row.get("dataset_name"),
            "original_image_path": row.get("original_image_path"),
            "failure": f"read_error:{type(exc).__name__}:{exc}",
        }

    h, w = gray.shape
    crop_box = (0, 0, w, h)
    preserve_224 = (
        bool(config.get("preserve_fvc2004_protocol_pixels_when_224", True))
        and row.get("dataset_name") in {"FVC2004train", "FVC2004test"}
        and w == size
        and h == size
    )
    if not preserve_224 and bool(config.get("foreground_crop_external", True)):
        crop_box = _foreground_bbox(gray)
        x0, y0, x1, y1 = crop_box
        gray = gray[y0:y1, x0:x1]

    ch, cw = gray.shape
    if preserve_224:
        standard = gray
        scale = 1.0
        pad = (0, 0, 0, 0)
    else:
        scale = min(size / max(cw, 1), size / max(ch, 1))
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        canvas = np.full((size, size), 255, dtype=np.uint8)
        left = (size - new_w) // 2
        top = (size - new_h) // 2
        canvas[top : top + new_h, left : left + new_w] = resized
        standard = canvas
        pad = (left, top, size - new_w - left, size - new_h - top)

    Image.fromarray(standard, mode="L").save(out_path)
    row["standard_sha256"] = sha256_file(out_path)
    row["image_width"] = size
    row["image_height"] = size
    row["image_mode"] = "L"
    summary = {
        "dataset_name": row.get("dataset_name"),
        "original_image_path": row.get("original_image_path"),
        "standard_image_path": str(out_path),
        "original_width": w,
        "original_height": h,
        "standard_width": size,
        "standard_height": size,
        "crop_box": json.dumps(crop_box),
        "scale_factor": scale,
        "pad_left_top_right_bottom": json.dumps(pad),
        "preserve_224_no_crop": preserve_224,
        "standard_sha256": row["standard_sha256"],
    }
    return row, summary


def preprocess_rows(master_rows: list[dict[str, Any]], config: dict[str, Any], results_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for idx, row in enumerate(master_rows):
        if not row.get("standard_required"):
            continue
        updated, outcome = standardize_image(row, config)
        master_rows[idx] = updated
        if outcome and "failure" in outcome:
            failures.append(outcome)
            row["standard_required"] = False
            row["prior_required"] = False
            row["recommended_use"] = "excluded"
            row["exclusion_reason"] = outcome["failure"]
            row["final_eval_forbidden"] = True
        elif outcome:
            summaries.append(outcome)
    write_csv(results_dir / "preprocess_summary.csv", summaries)
    write_csv(results_dir / "preprocess_failures.csv", failures)
    return summaries, failures

