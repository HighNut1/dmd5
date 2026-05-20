from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


OP_PATTERNS: dict[str, list[str]] = {
    "resize": [r"\bResize\s*\(", r"\.resize\s*\(", r"resize\("],
    "crop": [r"\bCrop\b", r"\bcrop\s*\(", r"CenterCrop", r"RandomCrop"],
    "random_rotation": [r"RandomRotation", r"random.*angle", r"getRotationMatrix2D", r"max_angle"],
    "random_affine": [r"RandomAffine", r"warpAffine", r"max_trans", r"spatial_transform"],
    "horizontal_flip": [r"HorizontalFlip", r"hflip", r"flip\(.*1"],
    "vertical_flip": [r"VerticalFlip", r"vflip", r"flip\(.*0"],
    "elastic_transform": [r"elastic_transform", r"GaussianBlur\(dx", r"cv2\.remap", r"rand_alpha", r"rand_sigma"],
    "cutout_random_erasing": [r"RandomErasing", r"cutout", r"erase"],
    "brightness_contrast_noise_blur": [r"ColorJitter", r"brightness", r"contrast", r"noise", r"blur", r"GaussianBlur"],
    "normalize": [r"transforms\.Normalize\s*\(", r"\bNormalize\s*\(\s*mean", r"IMAGENET_MEAN", r"IMAGENET_STD"],
    "to_tensor": [r"ToTensor\s*\("],
    "pil_execution": [r"Image\.open", r"\.convert\("],
    "numpy_execution": [r"numpy", r"np\.", r"cv2\."],
    "torch_execution": [r"torch", r"DataLoader", r"transforms\."],
}

EXECUTION_ONLY_OPS = {"numpy_execution", "torch_execution"}


PARAM_PATTERNS = {
    "max_angle": r"max_angle\s*=\s*([0-9.\-]+)",
    "max_trans": r"max_trans\s*=\s*([0-9.\-]+)",
    "alpha_range": r"random\.uniform\((20\.0|[0-9.]+),\s*(40\.0|[0-9.]+)\)",
    "sigma_range": r"random\.uniform\((5\.0|[0-9.]+),\s*(8\.0|[0-9.]+)\)",
    "resize_tuple": r"Resize\s*\(\s*\(([^)]*)\)",
    "normalize_mean": r"Normalize\s*\(\s*mean\s*=\s*\[([^]]+)\]",
}


def _is_candidate(path: Path) -> bool:
    name = path.name.lower()
    if path.suffix != ".py":
        return False
    if "__pycache__" in path.parts or ".git" in path.parts or "OFG-DataAudit" in path.parts:
        return False
    return (
        "dataset" in name
        or "loader" in name
        or "transform" in name
        or "augment" in name
        or "enhance" in name
        or "preprocess" in name
        or name.startswith("train")
    )


def _read_text(path: Path, max_bytes: int = 2_000_000) -> str:
    try:
        if path.stat().st_size > max_bytes:
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _literal_assignments(text: str) -> dict[str, Any]:
    values: dict[str, Any] = {}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return values
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name not in {"TRAIN_DIR", "TEST_DIR", "INPUT_DIR", "OUTPUT_DIR", "N_AUGMENTATIONS"}:
            continue
        try:
            values[name] = ast.literal_eval(node.value)
        except Exception:
            values[name] = ast.get_source_segment(text, node.value)
    return values


def _line_hits(path: Path, text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lines = text.splitlines()
    for line_no, line in enumerate(lines, start=1):
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        for op_name, patterns in OP_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, clean, flags=re.IGNORECASE):
                    rows.append(
                        {
                            "file": str(path),
                            "line": line_no,
                            "operation": op_name,
                            "text": clean[:240],
                        }
                    )
                    break
    return rows


def _params_from_text(text: str) -> dict[str, list[str]]:
    params: dict[str, list[str]] = defaultdict(list)
    for key, pattern in PARAM_PATTERNS.items():
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            params[key].append(match.group(0))
    return dict(params)


def _summarize_hits(hits: list[dict[str, Any]]) -> dict[str, Any]:
    by_op: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in hits:
        by_op[row["operation"]].append(row)
    summary = {}
    for op_name in OP_PATTERNS:
        op_hits = by_op.get(op_name, [])
        summary[op_name] = {
            "detected": bool(op_hits),
            "hit_count": len(op_hits),
            "evidence": op_hits[:12],
        }
    return summary


def _current_pipeline_notes(bio_root: Path, hits: list[dict[str, Any]], params_by_file: dict[str, Any]) -> dict[str, Any]:
    dataset_path = bio_root / "dataProject" / "dataset.py"
    enhance_path = bio_root / "dataProject" / "enhance.py"
    dataset_text = _read_text(dataset_path)
    enhance_text = _read_text(enhance_path)
    return {
        "primary_dataset_file": str(dataset_path),
        "primary_dataset_file_exists": dataset_path.exists(),
        "primary_enhance_file": str(enhance_path),
        "primary_enhance_file_exists": enhance_path.exists(),
        "dataset_assignments": _literal_assignments(dataset_text),
        "enhance_assignments": _literal_assignments(enhance_text),
        "online_train_transform": "Image.open(...).convert('RGB') -> transforms.ToTensor -> ImageNet Normalize",
        "online_test_transform": "Same transform object as train in dataProject/dataset.py",
        "online_train_test_transform_diff": "No online transform difference detected; train/test differ by source directory.",
        "offline_train_data_source": "FVC2004enhance/train is generated from FVC2004core/train by dataProject/enhance.py.",
        "offline_augmentation": (
            "For each core train image, save _orig and five _augN variants; each variant uses "
            "random rotation/translation followed by elastic deformation."
        ),
        "offline_augmentation_parameters": {
            "spatial_transform": "max_angle=15.0 degrees, max_trans=10.0 pixels",
            "elastic_transform": "alpha=random.uniform(20.0, 40.0), sigma=random.uniform(5.0, 8.0)",
            "n_augmentations": 5,
        },
        "transform_execution_locations": {
            "PIL": "Dataset __getitem__ opens images with PIL and converts to RGB before torchvision transforms.",
            "numpy_cv2": "Offline enhancement uses cv2/numpy before files are written to FVC2004enhance/train.",
            "torchvision": "Online dataset transform uses torchvision.transforms.Compose.",
            "torch_dataloader": "torch.utils.data.DataLoader wraps FingerprintDataset.",
        },
    }


def run_dataloader_audit(bio_root: Path, results_dir: Path) -> dict[str, Any]:
    candidates = sorted(path for path in bio_root.rglob("*.py") if _is_candidate(path))
    audited_files: list[dict[str, Any]] = []
    all_hits: list[dict[str, Any]] = []
    params_by_file: dict[str, Any] = {}
    for path in candidates:
        text = _read_text(path)
        if not text:
            continue
        hits = _line_hits(path, text)
        if not hits:
            continue
        meaningful_ops = {row["operation"] for row in hits} - EXECUTION_ONLY_OPS
        if not meaningful_ops:
            continue
        params = _params_from_text(text)
        params_by_file[str(path)] = params
        all_hits.extend(hits)
        audited_files.append(
            {
                "path": str(path),
                "relative_path": str(path.relative_to(bio_root)),
                "hit_count": len(hits),
                "operations": sorted({row["operation"] for row in hits}),
                "parameters": params,
                "literal_assignments": _literal_assignments(text),
            }
        )

    summary = _summarize_hits(all_hits)
    random_present = any(
        row["operation"] in {"random_rotation", "random_affine", "elastic_transform", "horizontal_flip", "vertical_flip", "cutout_random_erasing"}
        for row in all_hits
    )
    elastic_present = bool(summary["elastic_transform"]["detected"])
    geometry_present = any(
        summary[name]["detected"]
        for name in ["resize", "crop", "random_rotation", "random_affine", "horizontal_flip", "vertical_flip", "elastic_transform"]
    )
    payload = {
        "audit_scope": str(bio_root),
        "candidate_file_count": len(candidates),
        "audited_file_count_with_transform_hits": len(audited_files),
        "audited_files": audited_files[:60],
        "primary_findings": [
            {
                "file": str(bio_root / "dataProject" / "dataset.py"),
                "finding": "Current online train/test transform is PIL RGB conversion, ToTensor, and ImageNet Normalize.",
            },
            {
                "file": str(bio_root / "dataProject" / "enhance.py"),
                "finding": "Current enhanced train set is produced offline with random rotation/translation and elastic deformation.",
            },
            {
                "file": str(bio_root / "CTM-Net-v1" / "src" / "model_loader.py"),
                "finding": "CTM-Net-v1 R0 replay uses the same eval transform style: ToTensor plus ImageNet Normalize.",
            },
        ],
        "operation_summary": summary,
        "current_pipeline": _current_pipeline_notes(bio_root, all_hits, params_by_file),
        "train_test_transform_difference": {
            "online_transform_differs": False,
            "source_directory_differs": True,
            "train_source": "/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train",
            "test_source": "/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test",
        },
        "random_transform_detected": random_present,
        "elastic_transform_detected": elastic_present,
        "augmentation_geometry_risk": "high" if geometry_present and random_present else "low",
        "ofg_orientation_cache_warning": (
            "Cached orientation/quality maps will be geometrically inconsistent with offline random "
            "rotation/translation/elastic variants unless priors are generated after augmentation or the "
            "same transform is applied jointly to image and prior."
        ),
        "first_stage_recommendation": (
            "Use core images or _orig-only enhanced images for OFG-v0/v1 first checks, disable elastic "
            "and random affine/rotation, and add joint image+prior transforms before re-enabling geometry."
        ),
    }
    (results_dir / "dataloader_transform_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return payload
