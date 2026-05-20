from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import hamming_hex, path_is_under, write_csv


def _is_new_external(record: dict[str, Any]) -> bool:
    name = str(record.get("dataset_name", "")).lower()
    path = str(record.get("image_path", "")).lower()
    if "fvc2004" in name or "fvc2004" in path:
        return False
    if "/data/processed/train/" in path or "/data/processed/test/" in path:
        return False
    return True


def run_duplicate_audit(
    records: list[dict[str, Any]],
    current_test_root: Path,
    results_dir: Path,
    near_threshold: int = 4,
) -> dict[str, Any]:
    readable = [r for r in records if r.get("readable")]
    test_records = [r for r in readable if path_is_under(r["image_path"], current_test_root)]
    test_paths = {r["image_path"] for r in test_records}

    sha_groups: dict[str, list[dict]] = defaultdict(list)
    pixel_groups: dict[str, list[dict]] = defaultdict(list)
    for record in readable:
        if record.get("sha256"):
            sha_groups[record["sha256"]].append(record)
        if record.get("pixel_sha256"):
            pixel_groups[record["pixel_sha256"]].append(record)

    exact_rows: list[dict] = []
    exact_test_pairs: list[dict] = []
    for sha, group in sorted(sha_groups.items()):
        if len(group) < 2:
            continue
        test_group = [r for r in group if r["image_path"] in test_paths]
        for idx, record in enumerate(group):
            if idx == 0:
                continue
            row = {
                "duplicate_type": "file_sha256",
                "hash": sha,
                "reference_path": group[0]["image_path"],
                "duplicate_path": record["image_path"],
                "reference_dataset": group[0]["dataset_name"],
                "duplicate_dataset": record["dataset_name"],
                "group_size": len(group),
                "involves_fvc2004_test": bool(test_group),
                "duplicate_is_new_external": _is_new_external(record),
            }
            exact_rows.append(row)
        for test_record in test_group:
            for other in group:
                if other["image_path"] == test_record["image_path"]:
                    continue
                pair = {
                    "test_path": test_record["image_path"],
                    "candidate_path": other["image_path"],
                    "candidate_dataset": other["dataset_name"],
                    "sha256": sha,
                    "candidate_is_new_external": _is_new_external(other),
                }
                exact_test_pairs.append(pair)

    perceptual_rows: list[dict] = []
    pixel_test_pairs: list[dict] = []
    for pixel_hash, group in sorted(pixel_groups.items()):
        if len(group) < 2:
            continue
        test_group = [r for r in group if r["image_path"] in test_paths]
        if not test_group:
            continue
        for test_record in test_group:
            for other in group:
                if other["image_path"] == test_record["image_path"]:
                    continue
                row = {
                    "duplicate_type": "same_size_same_grayscale_pixels",
                    "test_path": test_record["image_path"],
                    "candidate_path": other["image_path"],
                    "candidate_dataset": other["dataset_name"],
                    "phash_hamming": hamming_hex(test_record.get("phash"), other.get("phash")),
                    "test_phash": test_record.get("phash"),
                    "candidate_phash": other.get("phash"),
                    "candidate_is_new_external": _is_new_external(other),
                }
                perceptual_rows.append(row)
                pixel_test_pairs.append(row)

    near_pairs: list[dict] = []
    non_test = [r for r in readable if r["image_path"] not in test_paths]
    for test_record in test_records:
        for other in non_test:
            if test_record.get("sha256") and test_record.get("sha256") == other.get("sha256"):
                continue
            dist = hamming_hex(test_record.get("phash"), other.get("phash"))
            if dist is None or dist > near_threshold:
                continue
            same_size = (
                test_record.get("image_width") == other.get("image_width")
                and test_record.get("image_height") == other.get("image_height")
            )
            row = {
                "duplicate_type": "near_phash",
                "test_path": test_record["image_path"],
                "candidate_path": other["image_path"],
                "candidate_dataset": other["dataset_name"],
                "phash_hamming": dist,
                "same_size": same_size,
                "test_phash": test_record.get("phash"),
                "candidate_phash": other.get("phash"),
                "candidate_is_new_external": _is_new_external(other),
            }
            near_pairs.append(row)
            perceptual_rows.append(row)

    write_csv(results_dir / "exact_duplicate_audit.csv", exact_rows)
    write_csv(results_dir / "perceptual_duplicate_audit.csv", perceptual_rows)

    unsafe_new_external_paths = {
        p["candidate_path"]
        for p in exact_test_pairs
        if p.get("candidate_is_new_external")
    }
    unsafe_new_external_paths.update(
        p["candidate_path"]
        for p in near_pairs + pixel_test_pairs
        if p.get("candidate_is_new_external")
    )
    unsafe_any_paths = {p["candidate_path"] for p in exact_test_pairs}
    unsafe_any_paths.update(p["candidate_path"] for p in near_pairs + pixel_test_pairs)
    summary = {
        "current_test_image_count": len(test_records),
        "exact_duplicate_group_count": sum(1 for group in sha_groups.values() if len(group) > 1),
        "exact_duplicate_row_count": len(exact_rows),
        "fvc2004_test_exact_duplicate_pair_count": len(exact_test_pairs),
        "fvc2004_test_pixel_duplicate_pair_count": len(pixel_test_pairs),
        "fvc2004_test_near_duplicate_pair_count": len(near_pairs),
        "new_external_exact_duplicate_with_test_count": sum(1 for p in exact_test_pairs if p.get("candidate_is_new_external")),
        "new_external_near_duplicate_with_test_count": sum(1 for p in near_pairs if p.get("candidate_is_new_external")),
        "exact_test_pairs": exact_test_pairs,
        "pixel_test_pairs": pixel_test_pairs,
        "near_test_pairs": near_pairs,
        "unsafe_new_external_paths": sorted(unsafe_new_external_paths),
        "unsafe_any_paths": sorted(unsafe_any_paths),
    }
    return summary

