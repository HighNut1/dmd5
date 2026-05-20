from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _box_filter(arr: np.ndarray, radius: int = 5) -> np.ndarray:
    pad = int(radius)
    padded = np.pad(arr.astype(np.float32), ((pad, pad), (pad, pad)), mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    size = 2 * pad + 1
    out = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    ) / float(size * size)
    return out.astype(np.float32)


def _normalize01(arr: np.ndarray) -> np.ndarray:
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)
    lo = float(np.percentile(arr[finite], 1))
    hi = float(np.percentile(arr[finite], 99))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def generate_prior(gray: np.ndarray) -> dict[str, np.ndarray]:
    gray = gray.astype(np.float32) / 255.0
    gy, gx = np.gradient(gray)
    jxx = _box_filter(gx * gx, radius=5)
    jyy = _box_filter(gy * gy, radius=5)
    jxy = _box_filter(gx * gy, radius=5)

    denom = jxx + jyy + 1e-6
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * (jxy ** 2)) / denom
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy + 1e-6)
    orientation_sin = np.sin(2.0 * theta).astype(np.float32)
    orientation_cos = np.cos(2.0 * theta).astype(np.float32)

    mean = _box_filter(gray, radius=7)
    mean_sq = _box_filter(gray * gray, radius=7)
    local_var = np.maximum(mean_sq - mean * mean, 0.0)
    grad_energy = _box_filter(gx * gx + gy * gy, radius=5)
    quality = (_normalize01(local_var) * 0.55 + _normalize01(grad_energy) * 0.25 + np.clip(coherence, 0, 1) * 0.20).astype(np.float32)
    threshold = max(0.03, float(np.percentile(quality, 35)))
    foreground = (quality >= threshold).astype(np.float32)
    valid = ((denom > float(np.percentile(denom, 20))) & (foreground > 0)).astype(np.float32)
    return {
        "orientation_sin": orientation_sin,
        "orientation_cos": orientation_cos,
        "quality": quality,
        "foreground": foreground,
        "valid": valid,
        "theta": theta.astype(np.float32),
    }


def _metrics(prior: dict[str, np.ndarray]) -> dict[str, Any]:
    arrays = [prior["orientation_sin"], prior["orientation_cos"], prior["quality"], prior["foreground"]]
    flat = np.concatenate([arr.reshape(-1) for arr in arrays])
    return {
        "foreground_ratio": float(np.mean(prior["foreground"] > 0)),
        "quality_mean": float(np.mean(prior["quality"])),
        "quality_std": float(np.std(prior["quality"])),
        "orientation_valid_ratio": float(np.mean(prior["valid"] > 0)),
        "nan_count": int(np.isnan(flat).sum()),
        "inf_count": int(np.isinf(flat).sum()),
    }


def _orientation_rgb(theta: np.ndarray, quality: np.ndarray, foreground: np.ndarray) -> Image.Image:
    hue = ((theta + (math.pi / 2.0)) / math.pi * 255.0).clip(0, 255).astype(np.uint8)
    sat = np.full_like(hue, 220, dtype=np.uint8)
    val = (np.clip(quality * foreground, 0, 1) * 255.0).astype(np.uint8)
    hsv = np.stack([hue, sat, val], axis=-1)
    return Image.fromarray(hsv, mode="HSV").convert("RGB")


def _save_debug(path: Path, image: Image.Image, prior: dict[str, np.ndarray]) -> None:
    gray = image.convert("L")
    w, h = gray.size
    quality = Image.fromarray((np.clip(prior["quality"], 0, 1) * 255).astype(np.uint8), mode="L").convert("RGB")
    fg = Image.fromarray((prior["foreground"] * 255).astype(np.uint8), mode="L").convert("RGB")
    orient = _orientation_rgb(prior["theta"], prior["quality"], prior["foreground"])
    panel = Image.new("RGB", (w * 4, h), (255, 255, 255))
    panel.paste(gray.convert("RGB"), (0, 0))
    panel.paste(orient.resize((w, h)), (w, 0))
    panel.paste(quality.resize((w, h)), (w * 2, 0))
    panel.paste(fg.resize((w, h)), (w * 3, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)


def _list_images(path: Path) -> list[Path]:
    if not path.exists() or not path.is_dir():
        return []
    return sorted(
        child for child in path.iterdir() if child.is_file() and child.suffix.lower() in IMAGE_EXTS
    )


def _summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "min": float(np.min(arr)), "max": float(np.max(arr))}


def run_prior_feasibility(scan_payload: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    rng = random.Random(20260519)
    debug_dir = results_dir / "prior_debug_samples"
    debug_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    split_payloads: list[dict[str, Any]] = []

    for split in scan_payload.get("leaf_splits", []):
        split_path = Path(split["path"])
        images = _list_images(split_path)
        if not images:
            continue
        sample = images[:]
        rng.shuffle(sample)
        sample = sorted(sample[:20])
        metrics: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for index, image_path in enumerate(sample):
            try:
                with Image.open(image_path) as image:
                    image.load()
                    gray = np.asarray(image.convert("L"), dtype=np.uint8)
                    prior = generate_prior(gray)
                    row = _metrics(prior)
                    row.update(
                        {
                            "split_name": split["split_name"],
                            "image_path": str(image_path),
                            "width": int(gray.shape[1]),
                            "height": int(gray.shape[0]),
                        }
                    )
                    metrics.append(row)
                    sample_rows.append(row)
                    if index < 5:
                        safe_name = split["split_name"].replace("/", "_")
                        _save_debug(debug_dir / f"{safe_name}_{image_path.stem}.png", image, prior)
            except Exception as exc:  # noqa: BLE001
                errors.append({"image_path": str(image_path), "error": str(exc)})

        foreground_values = [float(row["foreground_ratio"]) for row in metrics]
        quality_values = [float(row["quality_mean"]) for row in metrics]
        valid_values = [float(row["orientation_valid_ratio"]) for row in metrics]
        nan_count = sum(int(row["nan_count"]) for row in metrics)
        inf_count = sum(int(row["inf_count"]) for row in metrics)
        feasible = bool(metrics and nan_count == 0 and inf_count == 0 and np.mean(valid_values) > 0.05)
        summary_row = {
            "split_name": split["split_name"],
            "split_path": str(split_path),
            "available_images": len(images),
            "sampled_images": len(metrics),
            "error_count": len(errors),
            "foreground_ratio_mean": _summary(foreground_values)["mean"],
            "foreground_ratio_min": _summary(foreground_values)["min"],
            "foreground_ratio_max": _summary(foreground_values)["max"],
            "quality_mean": _summary(quality_values)["mean"],
            "orientation_valid_ratio_mean": _summary(valid_values)["mean"],
            "nan_count": nan_count,
            "inf_count": inf_count,
            "prior_generation_feasible": feasible,
        }
        summary_rows.append(summary_row)
        split_payloads.append({"summary": summary_row, "errors": errors[:20]})

    fields = [
        "split_name",
        "split_path",
        "available_images",
        "sampled_images",
        "error_count",
        "foreground_ratio_mean",
        "foreground_ratio_min",
        "foreground_ratio_max",
        "quality_mean",
        "orientation_valid_ratio_mean",
        "nan_count",
        "inf_count",
        "prior_generation_feasible",
    ]
    with (results_dir / "prior_feasibility_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({key: row.get(key) for key in fields})

    feasible_all = bool(summary_rows) and all(bool(row["prior_generation_feasible"]) for row in summary_rows)
    payload = {
        "method": "gradient_structure_tensor_orientation_and_local_variance_quality",
        "sample_policy": "deterministic random seed 20260519, max 20 images per leaf split, max 5 debug panels per split",
        "debug_dir": str(debug_dir),
        "split_summaries": split_payloads,
        "sample_metrics": sample_rows[:300],
        "prior_generation_feasible": feasible_all,
    }
    (results_dir / "prior_generation_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return payload

