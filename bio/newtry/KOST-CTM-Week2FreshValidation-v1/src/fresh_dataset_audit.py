"""Audit FVC2002_DB1_A without matching or scoring."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import DATASET_PATH, DATASET_REL, ROOT, rel_path, write_csv, write_json
from .image_path_parser import is_image, parse_image_path


def run() -> dict[str, Any]:
    files = sorted([p for p in DATASET_PATH.rglob("*") if p.is_file()])
    image_paths = [p for p in files if is_image(p)]
    parsed = [parse_image_path(p) for p in image_paths]
    duplicate_paths = [str(p) for p, c in Counter(image_paths).items() if c > 1]
    missing = [p for p in parsed if not p["parse_ok"] or not p["finger_id"] or not p["impression_id"]]
    by_finger: dict[str, list[str]] = defaultdict(list)
    exts = sorted(set(p.suffix.lower() for p in image_paths))
    for item in parsed:
        if item["parse_ok"]:
            by_finger[str(item["finger_id"])].append(str(item["impression_id"]))
    impressions_per_finger = {
        finger: len(set(imps))
        for finger, imps in sorted(by_finger.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0]))
    }
    counts = Counter(impressions_per_finger.values())
    parser_confidence = "high" if parsed and all(x["parser_confidence"] == "high" for x in parsed) else "mixed"
    rows = [
        {
            "index": i,
            "path": rel_path(item["path"]),
            "finger_id": item["finger_id"],
            "impression_id": item["impression_id"],
            "parser_confidence": item["parser_confidence"],
            "parse_rule": item["parse_rule"],
        }
        for i, item in enumerate(parsed)
    ]
    write_csv(
        ROOT / "results/fresh_image_manifest.csv",
        rows,
        ["index", "path", "finger_id", "impression_id", "parser_confidence", "parse_rule"],
    )
    audit_pass = DATASET_PATH.exists() and len(image_paths) > 0 and not missing and not duplicate_paths
    payload = {
        "dataset_path": DATASET_REL,
        "file_count": len(files),
        "image_count": len(image_paths),
        "image_extensions": exts,
        "parser_confidence": parser_confidence,
        "duplicate_paths": duplicate_paths,
        "missing_labels": [rel_path(x["path"]) for x in missing],
        "estimated_number_of_fingers": len(by_finger),
        "impressions_per_finger": impressions_per_finger,
        "impressions_per_finger_distribution": dict(sorted(counts.items())),
        "appears_used_in_training": "not indicated by Week1 inventory; user confirmation still required",
        "appears_used_in_tuning": "not indicated by Week1 inventory; user confirmation still required",
        "fresh_dataset_audit_pass": audit_pass,
        "no_matching_or_eval_run": True,
    }
    write_json(ROOT / "results/fresh_dataset_audit.json", payload)
    return payload
