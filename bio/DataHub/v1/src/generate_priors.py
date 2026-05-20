from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .common import ensure_dir, write_csv


def _prior_arrays(gray: np.ndarray) -> dict[str, np.ndarray]:
    gray_f = gray.astype(np.float32)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=5)
    gyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=5)
    gxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=5)
    orientation = 0.5 * np.arctan2(2.0 * gxy, gxx - gyy + 1e-6)
    denom = gxx + gyy + 1e-6
    coherence = np.sqrt((gxx - gyy) ** 2 + 4.0 * gxy * gxy) / denom
    local_mean = cv2.blur(gray_f, (15, 15))
    local_sq = cv2.blur(gray_f * gray_f, (15, 15))
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
    foreground = local_std > max(6.0, float(np.percentile(local_std, 55)) * 0.35)
    quality = np.clip(coherence, 0.0, 1.0) * np.clip(local_std / 45.0, 0.0, 1.0)
    valid = foreground & (quality > 0.03)
    return {
        "ori_sin": np.sin(2.0 * orientation).astype(np.float32),
        "ori_cos": np.cos(2.0 * orientation).astype(np.float32),
        "quality": quality.astype(np.float32),
        "foreground": foreground.astype(np.uint8),
        "valid": valid.astype(np.uint8),
    }


def _stats(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    quality = arrays["quality"]
    fg = arrays["foreground"].astype(bool)
    valid = arrays["valid"].astype(bool)
    target = quality[fg] if np.any(fg) else quality.reshape(-1)
    return {
        "foreground_ratio": float(np.mean(fg)),
        "quality_mean": float(np.mean(target)),
        "quality_std": float(np.std(target)),
        "orientation_valid_ratio": float(np.mean(valid)),
        "nan_count": int(sum(np.isnan(arrays[k]).sum() for k in ("ori_sin", "ori_cos", "quality"))),
        "inf_count": int(sum(np.isinf(arrays[k]).sum() for k in ("ori_sin", "ori_cos", "quality"))),
    }


def _normalize_u8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def _debug_panel(gray: np.ndarray, arrays: dict[str, np.ndarray], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    fg_rgb = cv2.cvtColor((arrays["foreground"] * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    q_rgb = cv2.applyColorMap(_normalize_u8(arrays["quality"]), cv2.COLORMAP_VIRIDIS)
    q_rgb = cv2.cvtColor(q_rgb, cv2.COLOR_BGR2RGB)
    angle = ((np.arctan2(arrays["ori_sin"], arrays["ori_cos"]) + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    o_rgb = cv2.applyColorMap(angle, cv2.COLORMAP_HSV)
    o_rgb = cv2.cvtColor(o_rgb, cv2.COLOR_BGR2RGB)
    o_rgb[arrays["valid"] == 0] = (35, 35, 35)
    h, w = gray.shape
    canvas = Image.new("RGB", (w * 4, h + 22), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (label, panel) in enumerate([("gray", gray_rgb), ("foreground", fg_rgb), ("quality", q_rgb), ("orientation", o_rgb)]):
        canvas.paste(Image.fromarray(panel), (i * w, 22))
        draw.text((i * w + 4, 4), label, fill=(0, 0, 0))
    canvas.save(out_path)


def generate_prior_for_row(row: dict[str, Any], config: dict[str, Any], results_dir: Path, debug_index: int | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    try:
        with Image.open(row["standard_image_path"]) as img:
            img.load()
            gray = np.array(img.convert("L"))
        arrays = _prior_arrays(gray)
        metadata = {
            "dataset_name": row.get("dataset_name"),
            "original_image_path": row.get("original_image_path"),
            "standard_image_path": row.get("standard_image_path"),
            "safe_id": row.get("safe_id"),
            "prior_policy": row.get("prior_policy"),
        }
        out_path = Path(row["prior_npz_path"])
        ensure_dir(out_path.parent)
        save = np.savez_compressed if config.get("compressed_priors", True) else np.savez
        save(
            out_path,
            ori_sin=arrays["ori_sin"],
            ori_cos=arrays["ori_cos"],
            quality=arrays["quality"],
            foreground=arrays["foreground"],
            metadata=json.dumps(metadata),
        )
        if debug_index is not None:
            debug_path = results_dir / "prior_debug_samples" / row["dataset_name"] / f"{debug_index:03d}_{row['safe_id']}.png"
            _debug_panel(gray, arrays, debug_path)
            row["debug_preview_path"] = str(debug_path)
        stat = _stats(arrays)
        return row, {
            "dataset_name": row.get("dataset_name"),
            "standard_image_path": row.get("standard_image_path"),
            "prior_npz_path": str(out_path),
            **stat,
        }
    except Exception as exc:
        return row, {
            "dataset_name": row.get("dataset_name"),
            "standard_image_path": row.get("standard_image_path"),
            "prior_npz_path": row.get("prior_npz_path"),
            "failure": f"prior_error:{type(exc).__name__}:{exc}",
        }


def generate_priors(master_rows: list[dict[str, Any]], config: dict[str, Any], results_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    debug_counts: dict[str, int] = defaultdict(int)
    debug_limit = int(config.get("debug_prior_panels_per_dataset", 20))
    for idx, row in enumerate(master_rows):
        if not row.get("prior_required"):
            continue
        debug_index = None
        if debug_counts[row["dataset_name"]] < debug_limit:
            debug_index = debug_counts[row["dataset_name"]]
            debug_counts[row["dataset_name"]] += 1
        updated, outcome = generate_prior_for_row(row, config, results_dir, debug_index)
        master_rows[idx] = updated
        if outcome and "failure" in outcome:
            failures.append(outcome)
            row["recommended_use"] = "excluded"
            row["exclusion_reason"] = outcome["failure"]
            row["final_eval_forbidden"] = True
        elif outcome:
            summaries.append(outcome)
    write_csv(results_dir / "prior_generation_summary.csv", summaries)
    write_csv(results_dir / "prior_generation_failures.csv", failures)
    return summaries, failures

