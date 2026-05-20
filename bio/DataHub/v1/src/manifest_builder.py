from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import write_csv


MASTER_FIELDS = [
    "dataset_name",
    "source_dataset_root",
    "original_image_path",
    "standard_image_path",
    "prior_npz_path",
    "debug_preview_path",
    "subject_id",
    "local_finger_id",
    "global_finger_id",
    "global_label_int",
    "impression_id",
    "hand",
    "db_name",
    "image_width",
    "image_height",
    "image_mode",
    "original_sha256",
    "standard_sha256",
    "phash",
    "identity_parse_confidence",
    "recommended_use",
    "split_recommendation",
    "supervised_ready",
    "ssl_ready",
    "final_eval_forbidden",
    "exclusion_reason",
    "license_status",
    "manual_license_check_required",
    "preprocessing_policy",
    "prior_policy",
    "augmentation_policy",
]


def apply_label_map(master_rows: list[dict[str, Any]], label_map: dict[str, int]) -> None:
    for row in master_rows:
        gid = row.get("global_finger_id", "")
        row["global_label_int"] = label_map.get(gid, -1)


def write_core_manifests(master_rows: list[dict[str, Any]], manifests_dir: Path) -> dict[str, int]:
    usable = [r for r in master_rows if not r.get("exclusion_reason") and r.get("standard_required")]
    current_train = [r for r in usable if r.get("dataset_name") == "FVC2004train"]
    current_test = [r for r in usable if r.get("dataset_name") == "FVC2004test"]
    external = [r for r in usable if r.get("dataset_name") in {"FVC2002", "FVC2006", "NIST14"} and not r.get("final_eval_forbidden")]
    external_supervised = [r for r in external if r.get("dataset_name") in {"FVC2002", "FVC2006"} and r.get("supervised_ready")]
    external_ssl = [r for r in external if r.get("ssl_ready")]
    external_prior = [r for r in external if r.get("prior_required")]
    external_val = [r for r in external_supervised if r.get("split_recommendation") == "external_supervised_val"]
    excluded = [r for r in master_rows if r.get("exclusion_reason") or r.get("recommended_use") == "excluded" or not r.get("standard_required")]

    outputs = {
        "datahub_master_manifest.csv": master_rows,
        "fvc2004_current_train_manifest.csv": current_train,
        "fvc2004_current_test_manifest.csv": current_test,
        "external_supervised_pretrain_manifest.csv": external_supervised,
        "external_ssl_pretrain_manifest.csv": external_ssl,
        "external_orientation_quality_pretrain_manifest.csv": external_prior,
        "external_validation_manifest.csv": external_val,
        "excluded_or_unsafe_manifest.csv": excluded,
    }
    counts: dict[str, int] = {}
    for name, rows in outputs.items():
        write_csv(manifests_dir / name, rows, MASTER_FIELDS)
        counts[name] = len(rows)
    write_csv(
        manifests_dir.parent / "results" / "manifest_counts.csv",
        [{"manifest": name, "row_count": count} for name, count in sorted(counts.items())],
        ["manifest", "row_count"],
    )
    return counts

