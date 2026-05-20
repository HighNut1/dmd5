from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif"}
CODE_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".toml", ".txt", ".md", ".npz", ".pth", ".pt"}
SKIP_DIR_NAMES = {"__pycache__", ".git", ".mypy_cache", ".pytest_cache", ".venv", "venv"}


def _iter_candidate_files(root: Path) -> list[Path]:
    output: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES]
        if "data/processed" in str(current).replace("\\", "/"):
            dirnames[:] = []
            continue
        for filename in filenames:
            path = current / filename
            if path.suffix.lower() in IMAGE_SUFFIXES:
                continue
            if path.suffix.lower() not in CODE_SUFFIXES:
                continue
            output.append(path)
    return output


def _contains_any(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords)


def _relativize(paths: list[Path]) -> list[str]:
    return [str(path) for path in sorted(paths)]


def _detect_dataset_roots() -> list[str]:
    candidates = [
        "/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train",
        "/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test",
        "/root/autodl-tmp/cui/bio/dataProject",
        "/root/autodl-tmp/cui/bio/data",
    ]
    return [path for path in candidates if Path(path).exists()]


def _path_warnings() -> list[str]:
    warnings: list[str] = []
    required_paths = [
        "/root/autodl-tmp/cui/bio/models/train.py",
        "/root/autodl-tmp/cui/bio/models/backbone/resnet34/model.py",
        "/root/autodl-tmp/cui/bio/dataProject/dataset.py",
        "/root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth",
    ]
    for path in required_paths:
        if not Path(path).exists():
            warnings.append(f"missing expected original resource: {path}")
    return warnings


def _extract_literal_paths_from_file(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    found = set(re.findall(r"/root/autodl-tmp/cui/bio/[^\n\"']+", text))
    return sorted(found)


def find_training_resources(search_roots: list[str]) -> dict[str, Any]:
    roots = [Path(root) for root in search_roots if Path(root).exists()]
    all_files: list[Path] = []
    for root in roots:
        all_files.extend(_iter_candidate_files(root))

    model_files = [
        path
        for path in all_files
        if path.suffix == ".py" and (_contains_any(str(path.name), ["model", "resnet", "backbone", "hash"]) or "/chaos_nn/" in str(path))
    ]
    dataset_files = [
        path
        for path in all_files
        if path.suffix == ".py" and _contains_any(str(path.name), ["dataset", "dataloader", "pair_sampler", "protocol"])
    ]
    train_scripts = [path for path in all_files if path.suffix == ".py" and _contains_any(str(path.name), ["train"])]
    eval_scripts = [path for path in all_files if path.suffix == ".py" and _contains_any(str(path.name), ["eval"])]
    extract_scripts = [
        path for path in all_files if path.suffix == ".py" and _contains_any(str(path.name), ["extract", "export", "embedding"])
    ]
    checkpoints = [path for path in all_files if path.suffix.lower() in {".pth", ".pt"}]

    likely_main_checkpoint_candidates = [
        Path("/root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth"),
        Path("/root/autodl-tmp/cui/bio/checkpoints/stage_margin_decorr/stage_margin_decorr_v2_best.pth"),
        Path("/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/checkpoints/v2_smoke_baseline_nomargin_nofloor_e5_s512_stage1_best.pth"),
    ]
    likely_main_checkpoint = next((str(path) for path in likely_main_checkpoint_candidates if path.exists()), None)

    likely_train_script_candidates = [
        Path("/root/autodl-tmp/cui/bio/models/train.py"),
        Path("/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/train/train_protocol_hardmine.py"),
        Path("/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/train/train_protocol_hardmine.py"),
    ]
    likely_train_script = next((str(path) for path in likely_train_script_candidates if path.exists()), None)

    likely_dataset_root = next(iter(_detect_dataset_roots()), None)

    import_risk_notes = [
        "models/train.py writes checkpoints to /root/autodl-tmp/cui/bio/checkpoints by default, so it should not be run directly for Stage A.",
        "dataProject/dataset.py hardcodes FVC2004enhance train and FVC2004core test paths and uses its own DataLoader settings.",
        "chaotic_system_cui_3_v2_KC-NCT-improve train scripts are for KC-NCT protected-template training, not the raw backbone baseline.",
        "A safe smoke test should wrap the original backbone model and loss locally inside stageA while reading old resources in read-only mode.",
    ]

    referenced_paths: list[str] = []
    for path in [
        Path("/root/autodl-tmp/cui/bio/models/train.py"),
        Path("/root/autodl-tmp/cui/bio/dataProject/dataset.py"),
        Path("/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/config.py"),
    ]:
        if path.exists():
            referenced_paths.extend(_extract_literal_paths_from_file(path))

    found = bool(model_files and dataset_files and train_scripts and checkpoints and likely_main_checkpoint and likely_train_script)
    recommendation_for_stageB = (
        "Stage B can reuse the original backbone model, dataset loader, and best_hashing_model checkpoint, "
        "but training should stay behind a stageA-style wrapper that redirects every checkpoint and cache write into the new experiment directory."
    )

    return {
        "found_model_files": _relativize(model_files[:25]),
        "found_dataset_files": _relativize(dataset_files[:25]),
        "found_train_scripts": _relativize(train_scripts[:25]),
        "found_eval_scripts": _relativize(eval_scripts[:25]),
        "found_extract_scripts": _relativize(extract_scripts[:25]),
        "found_checkpoints": _relativize(checkpoints[:40]),
        "likely_main_checkpoint": likely_main_checkpoint,
        "likely_train_script": likely_train_script,
        "likely_dataset_root": likely_dataset_root,
        "detected_data_paths": _detect_dataset_roots(),
        "referenced_literal_paths": sorted(set(referenced_paths)),
        "import_risk_notes": import_risk_notes,
        "path_warnings": _path_warnings(),
        "training_resources_found": found,
        "recommendation_for_stageB": recommendation_for_stageB,
    }
