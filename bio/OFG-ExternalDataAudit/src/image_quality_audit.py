from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import mean, median, write_csv


def _stats(values: list[float]) -> dict[str, float | str]:
    vals = [float(v) for v in values if v not in ("", None)]
    if not vals:
        return {"min": "", "max": "", "mean": "", "median": ""}
    return {
        "min": min(vals),
        "max": max(vals),
        "mean": mean(vals),
        "median": median(vals),
    }


def write_image_quality_audit(records: list[dict[str, Any]], results_dir: Path) -> list[dict]:
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("readable"):
            by_dataset[record["dataset_name"]].append(record)
    rows: list[dict] = []
    for dataset_name, items in sorted(by_dataset.items()):
        contrast = _stats([r.get("contrast_std") for r in items])
        blur = _stats([r.get("blur_proxy") for r in items])
        ridge = _stats([r.get("ridge_visibility_proxy") for r in items])
        rows.append(
            {
                "dataset_name": dataset_name,
                "readable_image_count": len(items),
                "contrast_std_min": contrast["min"],
                "contrast_std_max": contrast["max"],
                "contrast_std_mean": contrast["mean"],
                "contrast_std_median": contrast["median"],
                "blur_proxy_min": blur["min"],
                "blur_proxy_max": blur["max"],
                "blur_proxy_mean": blur["mean"],
                "blur_proxy_median": blur["median"],
                "ridge_visibility_proxy_min": ridge["min"],
                "ridge_visibility_proxy_max": ridge["max"],
                "ridge_visibility_proxy_mean": ridge["mean"],
                "ridge_visibility_proxy_median": ridge["median"],
            }
        )
    write_csv(results_dir / "image_quality_audit.csv", rows)
    return rows

