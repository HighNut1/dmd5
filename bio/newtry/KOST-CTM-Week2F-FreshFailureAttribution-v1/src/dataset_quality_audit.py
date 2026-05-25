"""Dataset and embedding quality diagnostics for FVC2002_DB1_A."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import BIO_ROOT, ROOT, WEEK2, component_features, load_g2_npz, quantile_summary, read_csv_dicts, write_csv, write_json


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else BIO_ROOT / path


def _split_map() -> dict[int, str]:
    rows = read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv")
    return {int(r["index"]): r["split"] for r in rows}


def _image_stats(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.float32)
            return {
                "ok": True,
                "width": int(img.width),
                "height": int(img.height),
                "pixel_mean": float(arr.mean()),
                "pixel_std": float(arr.std()),
            }
    except Exception as exc:  # pragma: no cover - diagnostic robustness
        return {"ok": False, "error": str(exc), "width": None, "height": None, "pixel_mean": None, "pixel_std": None}


def _quality_stats(prior_path: str) -> tuple[float | None, float | None]:
    if not prior_path:
        return None, None
    p = _resolve(prior_path)
    if not p.exists():
        return None, None
    try:
        with np.load(p, allow_pickle=False) as npz:
            if "quality" not in npz:
                return None, None
            q = np.asarray(npz["quality"], dtype=np.float32)
            return float(np.mean(q)), float(np.std(q))
    except Exception:
        return None, None


def run() -> dict[str, Any]:
    manifest = read_csv_dicts(WEEK2 / "results/fresh_image_manifest.csv")
    split_by_index = _split_map()
    g2 = load_g2_npz()
    feats = component_features(g2["z"])
    active_count = feats["active"].sum(axis=1)
    active_ratio = active_count / feats["active"].shape[1]
    soft_norm = np.linalg.norm(feats["soft"], axis=1)
    ternary_norm = np.linalg.norm(feats["ternary"], axis=1)
    rows: list[dict[str, Any]] = []
    corrupted = 0
    size_counter: Counter[str] = Counter()
    finger_counts: defaultdict[str, int] = defaultdict(int)
    prior_paths = g2["prior_npz_paths"]
    for idx, m in enumerate(manifest):
        path = _resolve(m["path"])
        stats = _image_stats(path)
        if not stats["ok"]:
            corrupted += 1
        else:
            size_counter[f'{stats["width"]}x{stats["height"]}'] += 1
        q_mean, q_std = _quality_stats(str(prior_paths[idx])) if idx < prior_paths.size else (None, None)
        finger_counts[m["finger_id"]] += 1
        rows.append(
            {
                "index": idx,
                "split": split_by_index.get(idx, ""),
                "finger_id": m["finger_id"],
                "impression_id": m["impression_id"],
                "width": stats.get("width"),
                "height": stats.get("height"),
                "pixel_mean": stats.get("pixel_mean"),
                "pixel_std": stats.get("pixel_std"),
                "quality_mean": q_mean,
                "quality_std": q_std,
                "active_count": float(active_count[idx]),
                "active_ratio": float(active_ratio[idx]),
                "soft_norm": float(soft_norm[idx]),
                "ternary_norm": float(ternary_norm[idx]),
                "corrupted": not stats["ok"],
            }
        )
    write_csv(
        ROOT / "results/dataset_quality_summary.csv",
        rows,
        [
            "index",
            "split",
            "finger_id",
            "impression_id",
            "width",
            "height",
            "pixel_mean",
            "pixel_std",
            "quality_mean",
            "quality_std",
            "active_count",
            "active_ratio",
            "soft_norm",
            "ternary_norm",
            "corrupted",
        ],
    )
    by_split: dict[str, Any] = {}
    for split in sorted(set(split_by_index.values())):
        split_rows = [r for r in rows if r["split"] == split]
        by_split[split] = {
            "num_images": len(split_rows),
            "pixel_mean": quantile_summary(np.asarray([r["pixel_mean"] for r in split_rows if r["pixel_mean"] is not None])),
            "pixel_std": quantile_summary(np.asarray([r["pixel_std"] for r in split_rows if r["pixel_std"] is not None])),
            "quality_mean": quantile_summary(np.asarray([r["quality_mean"] for r in split_rows if r["quality_mean"] is not None])),
            "active_count": quantile_summary(np.asarray([r["active_count"] for r in split_rows])),
            "active_ratio": quantile_summary(np.asarray([r["active_ratio"] for r in split_rows])),
            "soft_norm": quantile_summary(np.asarray([r["soft_norm"] for r in split_rows])),
            "ternary_norm": quantile_summary(np.asarray([r["ternary_norm"] for r in split_rows])),
        }
    cal_val_active = [
        r["active_count"]
        for r in rows
        if r["split"] in {"calibration", "validation"} and isinstance(r["active_count"], (int, float))
    ]
    final_active = [r["active_count"] for r in rows if r["split"] == "final" and isinstance(r["active_count"], (int, float))]
    quality_shift = None
    if by_split.get("final", {}).get("quality_mean", {}).get("mean") is not None:
        dev_q = []
        for split in ("calibration", "validation"):
            dev_q.extend([r["quality_mean"] for r in rows if r["split"] == split and r["quality_mean"] is not None])
        final_q = [r["quality_mean"] for r in rows if r["split"] == "final" and r["quality_mean"] is not None]
        if dev_q and final_q:
            quality_shift = float(np.mean(final_q) - np.mean(dev_q))
    payload = {
        "dataset_path": "data/processed/FVC2002/DB1_A",
        "image_count": len(rows),
        "corrupted_images": corrupted,
        "image_size_distribution": dict(size_counter),
        "per_finger_impression_count": dict(sorted(finger_counts.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0])),
        "split_summaries": by_split,
        "active_count_final_minus_dev_mean": float(np.mean(final_active) - np.mean(cal_val_active)) if cal_val_active and final_active else None,
        "quality_mean_final_minus_dev_mean": quality_shift,
        "quality_shift": "not_obvious" if quality_shift is None or abs(quality_shift) < 0.02 else "present",
        "active_count_shift": "small" if cal_val_active and final_active and abs(np.mean(final_active) - np.mean(cal_val_active)) < 10 else "possible",
        "missing_or_abnormal_samples": corrupted,
    }
    write_json(ROOT / "results/dataset_quality_audit.json", payload)
    return payload

