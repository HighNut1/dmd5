"""Filesystem-only inventory for possible future fresh validation data."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, markdown_table, now_iso, rel_path, write_csv, write_json, write_text


IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".wsq"}
PROTOCOL_HINTS = ("pair", "pairs", "protocol", "split", "genuine", "impostor")
USED_DATA_HINTS = ("fvc2004core", "fvc2004merge", "fvc2004enhance", "raw/fvc2004")
PRIORITY = [
    "FVC2002_DB1",
    "FVC2002_DB2",
    "FVC2002_DB3",
    "FVC2002_DB4",
    "FVC2004_other_DB_not_used",
    "other_unused_fvc_like_dataset",
]


def _candidate_roots() -> list[Path]:
    roots: set[Path] = set()
    for rel in ("dataProject", "data", "datasets"):
        p = BIO_ROOT / rel
        if p.exists() and p.is_dir():
            roots.add(p)
            # Common dataset containers deserve separate rows.
            for child in p.glob("*"):
                if child.is_dir() and re.search(r"fvc|dataset|db", child.name, re.IGNORECASE):
                    roots.add(child)
            for child in (p / "processed").glob("*") if (p / "processed").exists() else []:
                if child.is_dir():
                    roots.add(child)
                    for grandchild in child.glob("*"):
                        if grandchild.is_dir() and re.search(r"DB\d", grandchild.name, re.IGNORECASE):
                            roots.add(grandchild)
            for child in (p / "raw").glob("*") if (p / "raw").exists() else []:
                if child.is_dir():
                    roots.add(child)
                    for grandchild in child.glob("*"):
                        if grandchild.is_dir() and re.search(r"DB\d", grandchild.name, re.IGNORECASE):
                            roots.add(grandchild)
    for pattern in ("FVC*", "fvc*"):
        for p in BIO_ROOT.glob(pattern):
            if p.is_dir():
                roots.add(p)
    return sorted(roots, key=lambda x: x.as_posix())


def _dataset_id(path: Path) -> str:
    text = path.as_posix()
    m = re.search(r"(FVC20\d{2})(?:[_/-]?(DB\d))?", text, re.IGNORECASE)
    if m:
        base = m.group(1).upper()
        db = m.group(2).upper() if m.group(2) else ""
        return f"{base}_{db}" if db else base
    return path.name


def _priority_bucket(dataset_id: str, path: Path) -> str:
    did = dataset_id.upper()
    p = path.as_posix().lower()
    if "fvc2002" in did or "fvc2002" in p:
        for db in ("DB1", "DB2", "DB3", "DB4"):
            if db in did or db.lower() in p:
                return f"FVC2002_{db}"
        return "other_unused_fvc_like_dataset"
    if "fvc2004" in did and "core" not in p and "merge" not in p and "enhance" not in p:
        return "FVC2004_other_DB_not_used"
    if "fvc" in did.lower() or "fvc" in p:
        return "other_unused_fvc_like_dataset"
    return "other"


def _scan_dir(path: Path, max_files: int = 200000) -> dict[str, Any]:
    file_count = 0
    image_count = 0
    npz_count = 0
    protocol_count = 0
    sample_names: list[str] = []
    subject_tokens: set[str] = set()
    truncated = False
    for current, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "checkpoints", "runs"}]
        for name in files:
            file_count += 1
            if len(sample_names) < 12:
                sample_names.append(name)
            ext = Path(name).suffix.lower()
            lowered = name.lower()
            if ext in IMAGE_EXTS:
                image_count += 1
                m = re.match(r"([A-Za-z]*\d{1,5})[_-]", name)
                if m:
                    subject_tokens.add(m.group(1))
            if ext == ".npz":
                npz_count += 1
            if any(h in lowered for h in PROTOCOL_HINTS):
                protocol_count += 1
            if file_count >= max_files:
                truncated = True
                break
        if truncated:
            break
    return {
        "file_count": file_count,
        "image_count_estimate": image_count,
        "npz_count": npz_count,
        "protocol_file_count": protocol_count,
        "subject_finger_count_estimate": len(subject_tokens) if subject_tokens else "",
        "truncated": truncated,
        "sample_files": sample_names,
    }


def _classify(path: Path, dataset_id: str, stats: dict[str, Any]) -> dict[str, Any]:
    p = path.as_posix().lower()
    has_images = stats["image_count_estimate"] > 0
    appears_used = any(h in p for h in USED_DATA_HINTS)
    fvc_like = "fvc" in p or "fvc" in dataset_id.lower()
    unused_candidate = fvc_like and has_images and not appears_used and ("fvc2002" in p or "fvc2006" in p)
    if appears_used:
        confidence = "high"
        notes = "Path name matches dataset family used by the current protocol artifacts; do not treat as fresh."
    elif unused_candidate:
        confidence = "medium-high"
        notes = "Local FVC-like dataset not matching current FVC2004-derived paths; pre-registration still requires manual freshness confirmation before evaluation."
    elif fvc_like and has_images:
        confidence = "unknown"
        notes = "FVC-like local data found, but freshness cannot be established from path inventory alone."
    else:
        confidence = "low"
        notes = "Generic data directory; not enough evidence to mark as fresh."
    return {
        "has_labels": bool(stats["subject_finger_count_estimate"]) or stats["protocol_file_count"] > 0,
        "has_pair_protocol": stats["protocol_file_count"] > 0,
        "appears_used_in_training": "unknown",
        "appears_used_in_current_final": appears_used,
        "appears_used_in_threshold_selection": appears_used,
        "appears_unused_candidate": unused_candidate,
        "clearly_unused_candidate": unused_candidate,
        "confidence": confidence,
        "notes": notes,
        "priority_bucket": _priority_bucket(dataset_id, path),
    }


def run() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for root in _candidate_roots():
        dataset_id = _dataset_id(root)
        stats = _scan_dir(root)
        cls = _classify(root, dataset_id, stats)
        row = {
            "dataset_id": dataset_id,
            "path": rel_path(root),
            "file_count": stats["file_count"],
            "image_count_estimate": stats["image_count_estimate"],
            "subject/finger count estimate": stats["subject_finger_count_estimate"],
            "has_labels": cls["has_labels"],
            "has_pair_protocol": cls["has_pair_protocol"],
            "appears_used_in_training": cls["appears_used_in_training"],
            "appears_used_in_current_final": cls["appears_used_in_current_final"],
            "appears_used_in_threshold_selection": cls["appears_used_in_threshold_selection"],
            "appears_unused_candidate": cls["appears_unused_candidate"],
            "clearly_unused_candidate": cls["clearly_unused_candidate"],
            "confidence": cls["confidence"],
            "notes": cls["notes"],
            "priority_bucket": cls["priority_bucket"],
            "npz_count": stats["npz_count"],
            "protocol_file_count": stats["protocol_file_count"],
            "scan_truncated": stats["truncated"],
        }
        rows.append(row)
    rows.sort(key=lambda r: (PRIORITY.index(r["priority_bucket"]) if r["priority_bucket"] in PRIORITY else 99, r["path"]))
    fieldnames = [
        "dataset_id",
        "path",
        "file_count",
        "image_count_estimate",
        "subject/finger count estimate",
        "has_labels",
        "has_pair_protocol",
        "appears_used_in_training",
        "appears_used_in_current_final",
        "appears_used_in_threshold_selection",
        "appears_unused_candidate",
        "clearly_unused_candidate",
        "confidence",
        "notes",
        "priority_bucket",
        "npz_count",
        "protocol_file_count",
        "scan_truncated",
    ]
    write_csv(ROOT / "results/fresh_data_inventory.csv", rows, fieldnames)
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "inventory_only": True,
        "matching_or_eval_run": False,
        "kost_scores_computed": False,
        "fresh_eer_computed": False,
        "candidate_datasets": rows,
        "clearly_unused_candidates": [r for r in rows if r["clearly_unused_candidate"]],
    }
    write_json(ROOT / "results/fresh_data_inventory.json", payload)
    md_rows = [
        (
            r["dataset_id"],
            r["path"],
            r["image_count_estimate"],
            r["appears_used_in_current_final"],
            r["clearly_unused_candidate"],
            r["confidence"],
            r["notes"],
        )
        for r in rows
    ]
    md = f"""# Fresh Data Inventory

This is a filesystem inventory only. It does not run KOST matching, H1/G2 evaluation, thresholding, or fresh validation.

{markdown_table(["Dataset", "Path", "Images", "Used in current final", "Clearly unused candidate", "Confidence", "Notes"], md_rows)}
"""
    write_text(ROOT / "reports/fresh_data_inventory.md", md)
    return payload
