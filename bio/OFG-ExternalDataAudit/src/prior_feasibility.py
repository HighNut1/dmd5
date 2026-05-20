from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .common import ensure_dir, mean, median, stable_bucket, write_csv


def _sample_records(records: list[dict[str, Any]], max_per_dataset: int = 20) -> dict[str, list[dict]]:
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("readable"):
            by_dataset[record["dataset_name"]].append(record)
    sampled: dict[str, list[dict]] = {}
    for dataset, items in by_dataset.items():
        ordered = sorted(items, key=lambda r: (stable_bucket(r["image_path"], 1000000), r["image_path"]))
        sampled[dataset] = ordered[:max_per_dataset]
    return sampled


def _compute_prior_arrays(gray: np.ndarray) -> dict[str, np.ndarray]:
    gray_f = gray.astype(np.float32)
    if max(gray_f.shape) > 768:
        scale = 768.0 / max(gray_f.shape)
        gray_f = cv2.resize(gray_f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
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
        "orientation": orientation,
        "orientation_sin": np.sin(2.0 * orientation),
        "orientation_cos": np.cos(2.0 * orientation),
        "quality": quality,
        "foreground": foreground.astype(np.uint8),
        "valid": valid.astype(np.uint8),
        "local_std": local_std,
    }


def _stats(gray: np.ndarray, arrays: dict[str, np.ndarray]) -> dict[str, float | int]:
    orientation_sin = arrays["orientation_sin"]
    orientation_cos = arrays["orientation_cos"]
    quality = arrays["quality"]
    foreground = arrays["foreground"].astype(bool)
    valid = arrays["valid"].astype(bool)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    nan_count = int(sum(np.isnan(a).sum() for a in (orientation_sin, orientation_cos, quality)))
    inf_count = int(sum(np.isinf(a).sum() for a in (orientation_sin, orientation_cos, quality)))
    fg_quality = quality[foreground] if np.any(foreground) else quality.reshape(-1)
    return {
        "foreground_ratio": float(np.mean(foreground)),
        "quality_mean": float(np.mean(fg_quality)),
        "quality_std": float(np.std(fg_quality)),
        "orientation_valid_ratio": float(np.mean(valid)),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "ridge_visibility_proxy": float(np.mean(arrays["local_std"][foreground])) if np.any(foreground) else 0.0,
        "contrast_mean": float(np.mean(np.abs(gray.astype(np.float32) - np.mean(gray)))),
        "contrast_std": float(np.std(gray.astype(np.float32))),
        "blur_proxy": float(np.var(lap)),
    }


def _normalize_u8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def _save_panel(gray: np.ndarray, arrays: dict[str, np.ndarray], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    h, w = arrays["quality"].shape
    gray_small = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    gray_rgb = cv2.cvtColor(gray_small, cv2.COLOR_GRAY2RGB)
    fg = (arrays["foreground"] * 255).astype(np.uint8)
    fg_rgb = cv2.cvtColor(fg, cv2.COLOR_GRAY2RGB)
    quality_rgb = cv2.applyColorMap(_normalize_u8(arrays["quality"]), cv2.COLORMAP_VIRIDIS)
    quality_rgb = cv2.cvtColor(quality_rgb, cv2.COLOR_BGR2RGB)
    angle = ((arrays["orientation"] + np.pi / 2.0) / np.pi * 179.0).astype(np.uint8)
    orient_rgb = cv2.applyColorMap(angle, cv2.COLORMAP_HSV)
    orient_rgb = cv2.cvtColor(orient_rgb, cv2.COLOR_BGR2RGB)
    orient_rgb[arrays["valid"] == 0] = (40, 40, 40)
    panels = [gray_rgb, fg_rgb, quality_rgb, orient_rgb]
    tile_h, tile_w = h, w
    canvas = Image.new("RGB", (tile_w * 4, tile_h + 22), (255, 255, 255))
    labels = ["gray", "foreground", "quality", "orientation"]
    draw = ImageDraw.Draw(canvas)
    for i, panel in enumerate(panels):
        canvas.paste(Image.fromarray(panel), (i * tile_w, 22))
        draw.text((i * tile_w + 4, 4), labels[i], fill=(0, 0, 0))
    canvas.save(out_path)


def run_prior_feasibility(records: list[dict[str, Any]], results_dir: Path) -> tuple[list[dict], list[dict]]:
    sample_map = _sample_records(records, max_per_dataset=20)
    sample_rows: list[dict] = []
    for dataset_name, items in sorted(sample_map.items()):
        sample_dir = results_dir / "prior_debug_samples" / dataset_name
        ensure_dir(sample_dir)
        for idx, record in enumerate(items):
            try:
                with Image.open(record["image_path"]) as img:
                    img.load()
                    gray = np.array(img.convert("L"))
                arrays = _compute_prior_arrays(gray)
                stats = _stats(gray, arrays)
                debug_path = sample_dir / f"{idx:03d}_{Path(record['image_path']).stem}.png"
                _save_panel(gray, arrays, debug_path)
                row = {
                    "dataset_name": dataset_name,
                    "image_path": record["image_path"],
                    "debug_panel_path": str(debug_path),
                    "prior_status": "ok",
                    **stats,
                }
            except Exception as exc:
                row = {
                    "dataset_name": dataset_name,
                    "image_path": record["image_path"],
                    "debug_panel_path": "",
                    "prior_status": f"error:{type(exc).__name__}:{exc}",
                    "foreground_ratio": "",
                    "quality_mean": "",
                    "quality_std": "",
                    "orientation_valid_ratio": "",
                    "nan_count": "",
                    "inf_count": "",
                    "ridge_visibility_proxy": "",
                    "contrast_mean": "",
                    "contrast_std": "",
                    "blur_proxy": "",
                }
            sample_rows.append(row)

    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in sample_rows:
        by_dataset[row["dataset_name"]].append(row)
    summary_rows: list[dict] = []
    for dataset_name, items in sorted(by_dataset.items()):
        ok = [r for r in items if r.get("prior_status") == "ok"]
        valid_ratios = [float(r["orientation_valid_ratio"]) for r in ok if r.get("orientation_valid_ratio") != ""]
        quality_vals = [float(r["quality_mean"]) for r in ok if r.get("quality_mean") != ""]
        fg_vals = [float(r["foreground_ratio"]) for r in ok if r.get("foreground_ratio") != ""]
        feasible = bool(ok) and (mean(valid_ratios) or 0.0) > 0.05 and (mean(quality_vals) or 0.0) > 0.01
        summary_rows.append(
            {
                "dataset_name": dataset_name,
                "sample_count": len(items),
                "ok_count": len(ok),
                "error_count": len(items) - len(ok),
                "foreground_ratio_mean": mean(fg_vals),
                "foreground_ratio_median": median(fg_vals),
                "quality_mean_mean": mean(quality_vals),
                "quality_mean_median": median(quality_vals),
                "orientation_valid_ratio_mean": mean(valid_ratios),
                "orientation_valid_ratio_median": median(valid_ratios),
                "nan_count_total": sum(int(r.get("nan_count") or 0) for r in ok),
                "inf_count_total": sum(int(r.get("inf_count") or 0) for r in ok),
                "orientation_prior_generation_feasible": feasible,
                "notes": "small-sample debug only, no full prior cache generated",
            }
        )
    write_csv(results_dir / "prior_debug_index.csv", sample_rows)
    write_csv(results_dir / "prior_feasibility_summary.csv", summary_rows)
    return summary_rows, sample_rows

