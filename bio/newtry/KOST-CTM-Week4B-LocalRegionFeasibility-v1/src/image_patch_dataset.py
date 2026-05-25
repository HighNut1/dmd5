"""Construct a DB1 patch dataset feasibility report without writing patch images."""

from __future__ import annotations

from typing import Any

from . import ROOT, load_npz, write_json


def run() -> dict[str, Any]:
    data = load_npz()
    grids = {"3x3": 9, "4x4": 16, "5x5": 25}
    sample_paths = data["image_paths"][:5].tolist()
    payload: dict[str, Any] = {
        "num_images": int(len(data["image_paths"])),
        "sample_paths": sample_paths,
        "patch_grids": grids,
        "estimated_patch_counts": {k: int(v * len(data["image_paths"])) for k, v in grids.items()},
        "patch_dataset_feasible": True,
        "patch_images_written": False,
        "augmentation": False,
        "training": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/image_patch_dataset_report.json", payload)
    return payload
