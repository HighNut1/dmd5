from __future__ import annotations

import re
from pathlib import Path

from .common import IMAGE_EXTENSIONS, is_image_path, safe_rel


KEYWORDS = ("fvc2002", "fvc2004", "fvc2006", "nist14", "nist", "finger", "fingerprint")


def _count_image_candidates(root: Path) -> int:
    count = 0
    for path in root.rglob("*"):
        if path.is_file() and is_image_path(path):
            count += 1
    return count


def _dataset_name(path: Path, data_root: Path, used: set[str]) -> str:
    rel = path.relative_to(data_root)
    parts = rel.parts
    leaf = path.name
    if leaf in used or leaf.lower() in {"train", "test"}:
        name = "_".join(parts)
    elif len(parts) >= 2 and parts[0] == "raw" and leaf.startswith("FVC"):
        name = "raw_" + leaf
    else:
        name = leaf
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "dataset"
    while name in used:
        name = f"{name}_{len(used)}"
    used.add(name)
    return name


def _find_license_files(root: Path) -> list[str]:
    hits: list[str] = []
    patterns = ("license", "readme", "terms", "usage", "citation", "copying")
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if len(rel_parts) > 3:
            continue
        low = path.name.lower()
        if any(p in low for p in patterns):
            hits.append(str(path))
    return sorted(hits)[:20]


def discover_datasets(data_root: Path) -> list[dict]:
    """Discover non-overlapping candidate dataset roots below data_root."""
    candidates: list[Path] = []
    for group in ("processed", "raw"):
        group_root = data_root / group
        if not group_root.exists():
            continue
        for child in sorted(p for p in group_root.iterdir() if p.is_dir()):
            low = child.name.lower()
            image_count = _count_image_candidates(child)
            if image_count == 0:
                continue
            if any(k in low for k in KEYWORDS) or child.name.lower() in {"train", "test"} or image_count >= 10:
                candidates.append(child)

    for child in sorted(p for p in data_root.iterdir() if p.is_dir()):
        if child.name in {"processed", "raw"}:
            continue
        image_count = _count_image_candidates(child)
        if image_count and (any(k in child.name.lower() for k in KEYWORDS) or image_count >= 10):
            candidates.append(child)

    unique: list[Path] = []
    for path in sorted(set(candidates), key=lambda p: str(p)):
        if any(path == parent or str(path).startswith(str(parent) + "/") for parent in unique):
            continue
        unique.append(path)

    used: set[str] = set()
    datasets: list[dict] = []
    for root in unique:
        rel = safe_rel(root, data_root)
        image_count = _count_image_candidates(root)
        subdirs = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_dir())[:200]
        ext_counts: dict[str, int] = {}
        for path in root.rglob("*"):
            if path.is_file():
                ext = path.suffix.lower() or "<none>"
                if ext in IMAGE_EXTENSIONS:
                    ext_counts[ext] = ext_counts.get(ext, 0) + 1
        license_files = _find_license_files(root)
        datasets.append(
            {
                "dataset_name": _dataset_name(root, data_root, used),
                "root_path": str(root),
                "relative_root": rel,
                "image_count": image_count,
                "file_extensions": ext_counts,
                "subdirectories": subdirs,
                "discovery_reason": "keyword_or_image_volume",
                "license_files": license_files,
                "license_status": "found_metadata" if license_files else "unknown",
                "manual_license_check_required": not bool(license_files),
            }
        )
    return datasets

