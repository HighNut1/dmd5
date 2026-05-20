from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
FILENAME_RE = re.compile(
    r"^(?P<finger>[A-Za-z0-9]+)_(?P<impression>\d+)(?:_(?P<variant>.+))?$"
)


@dataclass(frozen=True)
class ImageRecord:
    path: str
    parent: str
    rel_path: str
    file_name: str
    stem: str
    suffix: str
    finger_id: str
    impression_id: int | None
    variant: str
    base_key: str
    valid_name: bool
    readable: bool
    corrupt_error: str
    image_format: str
    mode: str
    width: int | None
    height: int | None
    sha256: str
    size_bytes: int


def _safe_rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _split_name(path: Path, processed_root: Path) -> str:
    try:
        rel = path.resolve().relative_to(processed_root.resolve())
        return str(rel) if str(rel) != "." else "processed"
    except ValueError:
        return str(path)


def _parse_name(path: Path) -> dict[str, Any]:
    stem = path.stem
    match = FILENAME_RE.match(stem)
    if not match:
        parts = stem.split("_")
        finger = parts[0] if parts else stem
        return {
            "finger_id": finger,
            "impression_id": None,
            "variant": "_".join(parts[1:]) if len(parts) > 1 else "",
            "base_key": stem,
            "valid_name": False,
        }
    finger = match.group("finger")
    impression_text = match.group("impression")
    impression = int(impression_text)
    variant = match.group("variant") or ""
    return {
        "finger_id": finger,
        "impression_id": impression,
        "variant": variant,
        "base_key": f"{finger}_{impression}",
        "valid_name": True,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_one_image(path: Path, processed_root: Path) -> ImageRecord:
    parsed = _parse_name(path)
    sha = ""
    try:
        sha = _sha256_file(path)
    except OSError:
        pass

    readable = False
    error = ""
    image_format = ""
    mode = ""
    width: int | None = None
    height: int | None = None
    try:
        with Image.open(path) as img:
            img.load()
            readable = True
            image_format = str(img.format or "")
            mode = str(img.mode or "")
            width, height = int(img.size[0]), int(img.size[1])
    except Exception as exc:  # noqa: BLE001 - this is an audit, capture exact failures.
        error = str(exc)

    try:
        size_bytes = int(path.stat().st_size)
    except OSError:
        size_bytes = 0

    return ImageRecord(
        path=str(path),
        parent=str(path.parent),
        rel_path=_safe_rel(path, processed_root),
        file_name=path.name,
        stem=path.stem,
        suffix=path.suffix.lower(),
        finger_id=str(parsed["finger_id"]),
        impression_id=parsed["impression_id"],
        variant=str(parsed["variant"]),
        base_key=str(parsed["base_key"]),
        valid_name=bool(parsed["valid_name"]),
        readable=readable,
        corrupt_error=error,
        image_format=image_format,
        mode=mode,
        width=width,
        height=height,
        sha256=sha,
        size_bytes=size_bytes,
    )


def _list_images(root: Path, recursive: bool) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        path.resolve()
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def _direct_image_count(path: Path) -> int:
    if not path.exists() or not path.is_dir():
        return 0
    return sum(
        1
        for child in path.iterdir()
        if child.is_file() and child.suffix.lower() in IMAGE_EXTS
    )


def discover_scan_paths(processed_root: Path) -> list[dict[str, Any]]:
    requested = [
        processed_root,
        processed_root / "FVC2004core",
        processed_root / "FVC2004enhance",
        processed_root / "FVC2004core" / "train",
        processed_root / "FVC2004core" / "test",
        processed_root / "FVC2004enhance" / "train",
        processed_root / "FVC2004enhance" / "test",
    ]
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in requested:
        rows.append({"path": path, "source": "requested"})
        seen.add(path.resolve())

    if processed_root.exists():
        for path in sorted(p for p in processed_root.rglob("*") if p.is_dir()):
            if _direct_image_count(path) == 0:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            rows.append({"path": path, "source": "auto_discovered_leaf_image_dir"})
            seen.add(resolved)
    return rows


def _summarize_numbers(values: Iterable[int | float]) -> dict[str, Any]:
    seq = [float(v) for v in values]
    if not seq:
        return {"min": None, "max": None, "mean": None, "median": None}
    arr = np.asarray(seq, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
    }


def _summary_text(summary: dict[str, Any]) -> str:
    if summary.get("min") is None:
        return "n/a"
    return (
        f"min={summary['min']:.3g};max={summary['max']:.3g};"
        f"mean={summary['mean']:.3g};median={summary['median']:.3g}"
    )


def _records_for_path(
    scan_path: Path,
    all_records: dict[str, ImageRecord],
    recursive: bool,
) -> list[ImageRecord]:
    images = _list_images(scan_path, recursive=recursive)
    return [all_records[str(path)] for path in images if str(path) in all_records]


def _aggregate_split(
    scan_path: Path,
    source: str,
    exists: bool,
    recursive: bool,
    records: list[ImageRecord],
    processed_root: Path,
) -> dict[str, Any]:
    readable_records = [row for row in records if row.readable]
    finger_counts = Counter(row.finger_id for row in readable_records)
    impression_by_finger: dict[str, set[int]] = defaultdict(set)
    for row in readable_records:
        if row.impression_id is not None:
            impression_by_finger[row.finger_id].add(int(row.impression_id))

    image_sizes = Counter(
        f"{row.width}x{row.height}" for row in readable_records if row.width and row.height
    )
    duplicate_hash_groups = 0
    duplicate_image_count = 0
    hash_counts = Counter(row.sha256 for row in readable_records if row.sha256)
    for count in hash_counts.values():
        if count > 1:
            duplicate_hash_groups += 1
            duplicate_image_count += count

    class_balance = _summarize_numbers(finger_counts.values())
    impressions = _summarize_numbers(len(values) for values in impression_by_finger.values())
    return {
        "scan_path": str(scan_path),
        "split_name": _split_name(scan_path, processed_root),
        "path_source": source,
        "exists": bool(exists),
        "recursive": bool(recursive),
        "image_count": len(readable_records),
        "file_count_including_corrupt": len(records),
        "unique_finger_count": len(finger_counts),
        "unique_base_sample_count": len({row.base_key for row in readable_records}),
        "impressions_per_finger": _summary_text(impressions),
        "image_formats": json.dumps(dict(sorted(Counter(row.image_format for row in readable_records).items()))),
        "image_size_distribution": json.dumps(dict(sorted(image_sizes.items()))),
        "image_modes": json.dumps(dict(sorted(Counter(row.mode for row in readable_records).items()))),
        "class_balance": _summary_text(class_balance),
        "class_balance_min": class_balance["min"],
        "class_balance_max": class_balance["max"],
        "class_balance_mean": class_balance["mean"],
        "suffix_counts": json.dumps(dict(sorted(Counter(row.variant or "<none>" for row in readable_records).items()))),
        "duplicate_hash_groups": duplicate_hash_groups,
        "duplicate_image_count": duplicate_image_count,
        "missing_or_corrupt_count": len([row for row in records if not row.readable]),
        "invalid_filename_count": len([row for row in readable_records if not row.valid_name]),
    }


def _identity_rows(
    scan_path: Path,
    source: str,
    records: list[ImageRecord],
    processed_root: Path,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for row in records:
        if row.readable:
            grouped[row.finger_id].append(row)
    out: list[dict[str, Any]] = []
    for finger_id, items in sorted(grouped.items()):
        impressions = sorted(
            {int(item.impression_id) for item in items if item.impression_id is not None}
        )
        out.append(
            {
                "scan_path": str(scan_path),
                "split_name": _split_name(scan_path, processed_root),
                "path_source": source,
                "finger_id": finger_id,
                "image_count": len(items),
                "unique_impression_count": len(impressions),
                "impression_ids": " ".join(str(value) for value in impressions),
                "variant_counts": json.dumps(dict(sorted(Counter(item.variant or "<none>" for item in items).items()))),
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _duplicate_groups(records: list[ImageRecord], limit: int = 40) -> list[dict[str, Any]]:
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for row in records:
        if row.readable and row.sha256:
            groups[row.sha256].append(row)
    out = []
    for sha, items in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(items) <= 1:
            continue
        out.append(
            {
                "sha256": sha,
                "count": len(items),
                "paths": [item.path for item in items[:12]],
                "paths_omitted": max(0, len(items) - 12),
            }
        )
        if len(out) >= limit:
            break
    return out


def _get_records_for_dir(dir_path: Path, all_records: dict[str, ImageRecord]) -> list[ImageRecord]:
    return _records_for_path(dir_path, all_records, recursive=False)


def _overlap_payload(
    name: str,
    train_records: list[ImageRecord],
    test_records: list[ImageRecord],
) -> dict[str, Any]:
    train_readable = [row for row in train_records if row.readable]
    test_readable = [row for row in test_records if row.readable]
    train_ids = {row.finger_id for row in train_readable}
    test_ids = {row.finger_id for row in test_readable}
    train_bases = {row.base_key for row in train_readable}
    test_bases = {row.base_key for row in test_readable}
    train_hashes = {row.sha256 for row in train_readable if row.sha256}
    test_hashes = {row.sha256 for row in test_readable if row.sha256}
    return {
        "pair": name,
        "train_image_count": len(train_readable),
        "test_image_count": len(test_readable),
        "train_unique_fingers": len(train_ids),
        "test_unique_fingers": len(test_ids),
        "identity_overlap_count": len(train_ids & test_ids),
        "identity_overlap": sorted(train_ids & test_ids),
        "base_sample_overlap_count": len(train_bases & test_bases),
        "base_sample_overlap_examples": sorted(train_bases & test_bases)[:30],
        "exact_image_hash_overlap_count": len(train_hashes & test_hashes),
        "exact_image_hash_overlap_examples": sorted(train_hashes & test_hashes)[:12],
    }


def _audit_enhance_from_core(
    processed_root: Path,
    all_records: dict[str, ImageRecord],
) -> dict[str, Any]:
    core_train = _get_records_for_dir(processed_root / "FVC2004core" / "train", all_records)
    enhance_train = _get_records_for_dir(processed_root / "FVC2004enhance" / "train", all_records)
    core_by_base = {row.base_key: row for row in core_train if row.readable}
    enhance_by_base: dict[str, list[ImageRecord]] = defaultdict(list)
    for row in enhance_train:
        if row.readable:
            enhance_by_base[row.base_key].append(row)

    missing_base = sorted(set(core_by_base) - set(enhance_by_base))
    extra_base = sorted(set(enhance_by_base) - set(core_by_base))
    suffix_counts = Counter(row.variant or "<none>" for row in enhance_train if row.readable)
    orig_matches = 0
    orig_mismatches: list[dict[str, str]] = []
    for base_key, core_row in core_by_base.items():
        orig_rows = [row for row in enhance_by_base.get(base_key, []) if row.variant == "orig"]
        if not orig_rows:
            continue
        if orig_rows[0].sha256 == core_row.sha256:
            orig_matches += 1
        else:
            orig_mismatches.append(
                {
                    "base_key": base_key,
                    "core_path": core_row.path,
                    "enhance_orig_path": orig_rows[0].path,
                }
            )

    expected_per_base = Counter(
        len(items) for base_key, items in enhance_by_base.items() if base_key in core_by_base
    )
    from_core_augmented = (
        bool(core_by_base)
        and not missing_base
        and not extra_base
        and orig_matches == len(core_by_base)
        and suffix_counts.get("orig", 0) == len(core_by_base)
        and sum(count for suffix, count in suffix_counts.items() if str(suffix).startswith("aug")) > 0
    )
    return {
        "core_train_image_count": len([row for row in core_train if row.readable]),
        "enhance_train_image_count": len([row for row in enhance_train if row.readable]),
        "core_base_count": len(core_by_base),
        "enhance_base_count": len(enhance_by_base),
        "missing_core_base_in_enhance": missing_base[:50],
        "extra_enhance_base_not_in_core": extra_base[:50],
        "enhance_suffix_counts": dict(sorted(suffix_counts.items())),
        "enhance_items_per_core_base_distribution": dict(sorted(expected_per_base.items())),
        "orig_hash_matches_core_count": orig_matches,
        "orig_hash_mismatch_examples": orig_mismatches[:20],
        "enhance_data_appears_derived_from_core_train": from_core_augmented,
    }


def _audit_r0_replay(
    bio_root: Path,
    all_records: dict[str, ImageRecord],
) -> dict[str, Any]:
    meta_path = bio_root / "CTM-Net-v1" / "cache" / "r0_replay" / "meta.json"
    train_npz = bio_root / "CTM-Net-v1" / "cache" / "r0_replay" / "train_embeddings.npz"
    test_npz = bio_root / "CTM-Net-v1" / "cache" / "r0_replay" / "test_embeddings.npz"
    payload: dict[str, Any] = {
        "meta_path": str(meta_path),
        "meta_exists": meta_path.exists(),
        "train_npz": str(train_npz),
        "train_npz_exists": train_npz.exists(),
        "test_npz": str(test_npz),
        "test_npz_exists": test_npz.exists(),
    }
    if meta_path.exists():
        try:
            payload["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            payload["meta_error"] = str(exc)

    for split, npz_path in [("train", train_npz), ("test", test_npz)]:
        if not npz_path.exists():
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                shape = list(data["embeddings"].shape) if "embeddings" in data.files else None
                paths = [str(item) for item in data["image_paths"].tolist()] if "image_paths" in data.files else []
                existing = [path for path in paths if Path(path).exists()]
                readable = [path for path in paths if path in all_records and all_records[path].readable]
                labels_shape = list(data["labels"].shape) if "labels" in data.files else None
                payload[f"{split}_embedding_shape"] = shape
                payload[f"{split}_labels_shape"] = labels_shape
                payload[f"{split}_image_path_count"] = len(paths)
                payload[f"{split}_image_paths_exist_count"] = len(existing)
                payload[f"{split}_image_paths_readable_count"] = len(readable)
                payload[f"{split}_missing_path_examples"] = [path for path in paths if not Path(path).exists()][:20]
                payload[f"{split}_unique_fingers_in_npz"] = len(set(data["user_ids"].tolist())) if "user_ids" in data.files else None
        except Exception as exc:  # noqa: BLE001
            payload[f"{split}_npz_error"] = str(exc)

    train_count = payload.get("train_embedding_shape", [None])[0] if payload.get("train_embedding_shape") else None
    test_count = payload.get("test_embedding_shape", [None])[0] if payload.get("test_embedding_shape") else None
    payload["train_embeddings_3360_match_real_images"] = bool(
        train_count == 3360
        and payload.get("train_image_path_count") == 3360
        and payload.get("train_image_paths_readable_count") == 3360
    )
    payload["test_embeddings_240_match_real_images"] = bool(
        test_count == 240
        and payload.get("test_image_path_count") == 240
        and payload.get("test_image_paths_readable_count") == 240
    )
    return payload


def _leaf_split_rows(
    processed_root: Path,
    all_records: dict[str, ImageRecord],
) -> list[dict[str, Any]]:
    rows = []
    if not processed_root.exists():
        return rows
    for path in sorted(p for p in processed_root.rglob("*") if p.is_dir()):
        records = _records_for_path(path, all_records, recursive=False)
        readable = [row for row in records if row.readable]
        if not readable:
            continue
        if "datacheck_reports" in path.parts:
            continue
        rows.append(
            {
                "path": str(path),
                "split_name": _split_name(path, processed_root),
                "image_count": len(readable),
                "unique_finger_count": len({row.finger_id for row in readable}),
            }
        )
    return rows


def run_dataset_scan(bio_root: Path, results_dir: Path) -> dict[str, Any]:
    processed_root = bio_root / "data" / "processed"
    scan_entries = discover_scan_paths(processed_root)

    all_image_paths = _list_images(processed_root, recursive=True)
    all_records: dict[str, ImageRecord] = {
        str(path): _scan_one_image(path, processed_root) for path in all_image_paths
    }

    inventory_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    scan_record_map: dict[str, list[ImageRecord]] = {}
    missing_scan_paths: list[str] = []
    for entry in scan_entries:
        scan_path = Path(entry["path"])
        exists = scan_path.exists() and scan_path.is_dir()
        if not exists:
            missing_scan_paths.append(str(scan_path))
        recursive = _direct_image_count(scan_path) == 0
        if scan_path == processed_root:
            recursive = True
        records = _records_for_path(scan_path, all_records, recursive=recursive) if exists else []
        scan_record_map[str(scan_path)] = records
        inventory_rows.append(
            _aggregate_split(
                scan_path=scan_path,
                source=str(entry["source"]),
                exists=exists,
                recursive=recursive,
                records=records,
                processed_root=processed_root,
            )
        )
        identity_rows.extend(_identity_rows(scan_path, str(entry["source"]), records, processed_root))

    inventory_fields = [
        "scan_path",
        "split_name",
        "path_source",
        "exists",
        "recursive",
        "image_count",
        "file_count_including_corrupt",
        "unique_finger_count",
        "unique_base_sample_count",
        "impressions_per_finger",
        "image_formats",
        "image_size_distribution",
        "image_modes",
        "class_balance",
        "class_balance_min",
        "class_balance_max",
        "class_balance_mean",
        "suffix_counts",
        "duplicate_hash_groups",
        "duplicate_image_count",
        "missing_or_corrupt_count",
        "invalid_filename_count",
    ]
    identity_fields = [
        "scan_path",
        "split_name",
        "path_source",
        "finger_id",
        "image_count",
        "unique_impression_count",
        "impression_ids",
        "variant_counts",
    ]
    _write_csv(results_dir / "dataset_inventory.csv", inventory_rows, inventory_fields)
    _write_csv(results_dir / "dataset_identity_summary.csv", identity_rows, identity_fields)

    current_train = processed_root / "FVC2004enhance" / "train"
    current_test = processed_root / "FVC2004core" / "test"
    overlap_pairs = [
        _overlap_payload(
            "current_enhance_train_vs_core_test",
            _get_records_for_dir(current_train, all_records),
            _get_records_for_dir(current_test, all_records),
        ),
        _overlap_payload(
            "core_train_vs_core_test",
            _get_records_for_dir(processed_root / "FVC2004core" / "train", all_records),
            _get_records_for_dir(processed_root / "FVC2004core" / "test", all_records),
        ),
        _overlap_payload(
            "merge_train_vs_merge_test",
            _get_records_for_dir(processed_root / "FVC2004merge" / "train", all_records),
            _get_records_for_dir(processed_root / "FVC2004merge" / "test", all_records),
        ),
        _overlap_payload(
            "processed_train_vs_processed_test",
            _get_records_for_dir(processed_root / "train", all_records),
            _get_records_for_dir(processed_root / "test", all_records),
        ),
    ]
    train_test_overlap = {
        "pairs": overlap_pairs,
        "current_train_test_identity_overlap": overlap_pairs[0]["identity_overlap_count"],
        "current_train_test_identity_overlap_ids": overlap_pairs[0]["identity_overlap"],
    }
    (results_dir / "train_test_overlap_audit.json").write_text(
        json.dumps(train_test_overlap, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    corrupt = [row for row in all_records.values() if not row.readable]
    image_integrity = {
        "processed_root": str(processed_root),
        "total_scanned_image_files_under_processed": len(all_records),
        "missing_scan_paths": missing_scan_paths,
        "corrupt_images": [
            {"path": row.path, "error": row.corrupt_error} for row in corrupt[:100]
        ],
        "corrupt_image_count": len(corrupt),
        "duplicate_hash_groups": _duplicate_groups(list(all_records.values())),
        "enhance_from_core_audit": _audit_enhance_from_core(processed_root, all_records),
        "r0_replay_alignment": _audit_r0_replay(bio_root, all_records),
    }
    (results_dir / "image_integrity_audit.json").write_text(
        json.dumps(image_integrity, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    by_path = {row["scan_path"]: row for row in inventory_rows}
    return {
        "processed_root": str(processed_root),
        "inventory_rows": inventory_rows,
        "identity_rows": identity_rows,
        "by_path": by_path,
        "all_records": [record.__dict__ for record in all_records.values()],
        "leaf_splits": _leaf_split_rows(processed_root, all_records),
        "train_test_overlap": train_test_overlap,
        "image_integrity": image_integrity,
    }

