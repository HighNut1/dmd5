from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


RISK_ROWS = [
    {
        "operation": "ToTensor",
        "summary_key": "to_tensor",
        "random": False,
        "parameter_range": "none",
        "geometry_affects_cached_prior": False,
        "recommended_action": "keep",
        "reason": "Tensor conversion does not change geometry.",
    },
    {
        "operation": "Normalize",
        "summary_key": "normalize",
        "random": False,
        "parameter_range": "ImageNet mean/std in current loaders",
        "geometry_affects_cached_prior": False,
        "recommended_action": "keep",
        "reason": "Channel normalization does not move pixels; prior maps remain aligned.",
    },
    {
        "operation": "Resize",
        "summary_key": "resize",
        "random": False,
        "parameter_range": "224x224 in existing resize-based pipelines",
        "geometry_affects_cached_prior": True,
        "recommended_action": "keep only if prior is generated after resize or resized jointly",
        "reason": "Deterministic resize is safe when image and prior share the same coordinate system.",
    },
    {
        "operation": "Crop",
        "summary_key": "crop",
        "random": False,
        "parameter_range": "center/foreground/patch crops found in non-primary modules",
        "geometry_affects_cached_prior": True,
        "recommended_action": "joint transform required",
        "reason": "Cropping changes coordinates; cached full-image priors must be cropped identically.",
    },
    {
        "operation": "Random rotation",
        "summary_key": "random_rotation",
        "random": True,
        "parameter_range": "dataProject/enhance.py max_angle=15.0",
        "geometry_affects_cached_prior": True,
        "recommended_action": "disable for OFG-v1 first stage, then re-enable only as joint image+prior transform",
        "reason": "Rotating the image without rotating and angle-correcting orientation maps breaks alignment.",
    },
    {
        "operation": "Random affine / translation",
        "summary_key": "random_affine",
        "random": True,
        "parameter_range": "dataProject/enhance.py max_trans=10.0 pixels",
        "geometry_affects_cached_prior": True,
        "recommended_action": "disable for OFG-v1 first stage, then re-enable only as joint image+prior transform",
        "reason": "Translation/affine warp moves ridges relative to cached orientation and quality maps.",
    },
    {
        "operation": "Elastic transform",
        "summary_key": "elastic_transform",
        "random": True,
        "parameter_range": "alpha 20.0-40.0, sigma 5.0-8.0",
        "geometry_affects_cached_prior": True,
        "recommended_action": "disable in OFG-v1 first stage",
        "reason": "Dense nonlinear warp is high risk; vector-field orientation correction is nontrivial.",
    },
    {
        "operation": "Horizontal flip",
        "summary_key": "horizontal_flip",
        "random": True,
        "parameter_range": "not detected in primary loader",
        "geometry_affects_cached_prior": True,
        "recommended_action": "do not enable unless labels/protocol and orientation transform are reviewed",
        "reason": "Flips alter handedness and orientation sign conventions.",
    },
    {
        "operation": "Vertical flip",
        "summary_key": "vertical_flip",
        "random": True,
        "parameter_range": "not detected in primary loader",
        "geometry_affects_cached_prior": True,
        "recommended_action": "do not enable unless labels/protocol and orientation transform are reviewed",
        "reason": "Flips alter ridge orientation coordinates.",
    },
    {
        "operation": "Cutout / random erasing",
        "summary_key": "cutout_random_erasing",
        "random": True,
        "parameter_range": "not detected",
        "geometry_affects_cached_prior": False,
        "recommended_action": "avoid until OFG baseline is stable",
        "reason": "Masking does not move coordinates but can desynchronize cached quality from visible texture.",
    },
    {
        "operation": "Brightness / contrast / noise / blur",
        "summary_key": "brightness_contrast_noise_blur",
        "random": True,
        "parameter_range": "blur appears in elastic smoothing code; no primary online ColorJitter detected",
        "geometry_affects_cached_prior": False,
        "recommended_action": "mild photometric transforms may be kept; severe blur/noise should recompute quality",
        "reason": "Photometric transforms preserve orientation geometry but can change quality/foreground confidence.",
    },
]


def run_augmentation_audit(dataloader_audit: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    summary = dataloader_audit.get("operation_summary", {})
    rows: list[dict[str, Any]] = []
    for template in RISK_ROWS:
        key = template["summary_key"]
        op_summary = summary.get(key, {})
        evidence = op_summary.get("evidence", [])[:4]
        row = dict(template)
        row["detected"] = bool(op_summary.get("detected", False))
        row["hit_count"] = int(op_summary.get("hit_count", 0) or 0)
        row["evidence_files"] = "; ".join(
            f"{Path(item['file']).name}:{item['line']}" for item in evidence
        )
        row["evidence_text"] = " | ".join(str(item.get("text", ""))[:120] for item in evidence)
        rows.append(row)

    fields = [
        "operation",
        "detected",
        "hit_count",
        "random",
        "parameter_range",
        "geometry_affects_cached_prior",
        "recommended_action",
        "reason",
        "evidence_files",
        "evidence_text",
    ]
    path = results_dir / "augmentation_risk_report.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})

    high_risk_detected = any(
        row["detected"] and row["geometry_affects_cached_prior"] and row["random"]
        for row in rows
    )
    return {
        "rows": rows,
        "high_risk_detected": high_risk_detected,
        "augmentation_geometry_risk": "high" if high_risk_detected else "low",
        "elastic_transform_detected": bool(summary.get("elastic_transform", {}).get("detected", False)),
    }

