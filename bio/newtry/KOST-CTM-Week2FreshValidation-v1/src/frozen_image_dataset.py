"""Deterministic fresh image loader manifest for Week2B.

The split is treated as immutable. This module maps the frozen raw FVC2002
paths to existing read-only DataHub standard images and OFG prior files.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, read_csv_dicts, read_json, rel_path, sha256_file, sha256_text, write_csv, write_json


EXPECTED_SPLIT_HASH = "a80f9bafd90c851f96ea18126259943a3b6956c65f385dd107d3c13c7901f679"
DATAHUB_MASTER = BIO_ROOT / "DataHub/v1/manifests/datahub_master_manifest.csv"
FRESH_DATAHUB_MANIFEST = ROOT / "cache/fresh_fvc2002_db1_datahub_manifest.csv"

FIELDS = [
    "index",
    "path",
    "original_image_path",
    "standard_image_path",
    "prior_npz_path",
    "finger_id",
    "impression_id",
    "split",
    "global_finger_id",
    "local_finger_id",
    "global_label_int",
    "standard_sha256",
    "preprocessing_policy",
    "prior_policy",
]


def _abs_path(text: str) -> str:
    path = Path(text)
    if not path.is_absolute():
        path = BIO_ROOT / path
    return path.resolve().as_posix()


def _load_datahub_index() -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    if not DATAHUB_MASTER.exists():
        return index
    with DATAHUB_MASTER.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            original = row.get("original_image_path", "")
            if original:
                index[Path(original).resolve().as_posix()] = row
    return index


def build_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split_json = read_json(ROOT / "results/fresh_split_manifest.json", {})
    split_hash = split_json.get("split_hash")
    split_rows = sorted(read_csv_dicts(ROOT / "results/fresh_split_manifest.csv"), key=lambda r: int(r["index"]))
    datahub = _load_datahub_index()
    out_rows: list[dict[str, Any]] = []
    missing_datahub: list[str] = []
    missing_standard: list[str] = []
    missing_prior: list[str] = []
    for row in split_rows:
        original = _abs_path(row["path"])
        dh = datahub.get(original)
        if not dh:
            missing_datahub.append(row["path"])
            continue
        standard = Path(dh.get("standard_image_path", ""))
        prior = Path(dh.get("prior_npz_path", ""))
        if not standard.exists():
            missing_standard.append(dh.get("standard_image_path", ""))
        if not prior.exists():
            missing_prior.append(dh.get("prior_npz_path", ""))
        out_rows.append(
            {
                "index": row["index"],
                "path": row["path"],
                "original_image_path": original,
                "standard_image_path": dh.get("standard_image_path", ""),
                "prior_npz_path": dh.get("prior_npz_path", ""),
                "finger_id": row["finger_id"],
                "impression_id": row["impression_id"],
                "split": row["split"],
                "global_finger_id": dh.get("global_finger_id", f"FVC2002::DB1_A::{row['finger_id']}"),
                "local_finger_id": dh.get("local_finger_id", row["finger_id"]),
                "global_label_int": dh.get("global_label_int", ""),
                "standard_sha256": dh.get("standard_sha256", sha256_file(standard) or ""),
                "preprocessing_policy": dh.get("preprocessing_policy", ""),
                "prior_policy": dh.get("prior_policy", ""),
            }
        )
    image_order_hash = sha256_text("\n".join(str(row["path"]) for row in split_rows))
    standard_order_hash = sha256_text("\n".join(str(row.get("standard_image_path", "")) for row in out_rows))
    report = {
        "split_hash": split_hash,
        "expected_split_hash": EXPECTED_SPLIT_HASH,
        "split_hash_match": split_hash == EXPECTED_SPLIT_HASH,
        "image_count": len(split_rows),
        "mapped_count": len(out_rows),
        "missing_datahub_mapping_count": len(missing_datahub),
        "missing_standard_image_count": len(missing_standard),
        "missing_prior_npz_count": len(missing_prior),
        "missing_datahub_mapping_examples": missing_datahub[:5],
        "missing_standard_image_examples": missing_standard[:5],
        "missing_prior_npz_examples": missing_prior[:5],
        "image_order_hash": image_order_hash,
        "standard_order_hash": standard_order_hash,
        "split_labels_preserved": True,
        "no_augmentation": True,
        "deterministic_preprocessing": True,
        "h1_transform": "DataHub standard 224 image + ImageNet RGB normalization",
        "g2_transform": "DataHub standard 224 image + OFG ori_sin/ori_cos/quality prior channels + ImageNet RGB normalization",
        "manifest_path": rel_path(FRESH_DATAHUB_MANIFEST),
    }
    return out_rows, report


def run() -> dict[str, Any]:
    rows, report = build_rows()
    write_csv(FRESH_DATAHUB_MANIFEST, rows, FIELDS)
    report["manifest_sha256"] = sha256_file(FRESH_DATAHUB_MANIFEST)
    report["frozen_image_dataset_pass"] = (
        report["split_hash_match"]
        and report["image_count"] == report["mapped_count"]
        and report["missing_standard_image_count"] == 0
        and report["missing_prior_npz_count"] == 0
    )
    write_json(ROOT / "results/frozen_image_dataset_report.json", report)
    return report


def manifest_path() -> Path:
    return FRESH_DATAHUB_MANIFEST
