from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import ensure_dir, path_is_under, stable_bucket, write_csv


MANIFEST_FIELDS = [
    "dataset_name",
    "split_recommendation",
    "image_path",
    "subject_id",
    "finger_id",
    "impression_id",
    "hand",
    "image_width",
    "image_height",
    "image_mode",
    "sha256",
    "phash",
    "identity_parse_confidence",
    "recommended_use",
    "exclusion_reason",
]


def _is_fvc2004(record: dict[str, Any]) -> bool:
    return "fvc2004" in str(record.get("dataset_name", "")).lower() or "fvc2004" in str(record.get("image_path", "")).lower()


def _is_new_external(record: dict[str, Any]) -> bool:
    path = str(record.get("image_path", "")).lower()
    if _is_fvc2004(record):
        return False
    if "/data/processed/train/" in path or "/data/processed/test/" in path:
        return False
    return True


def _manifest_row(record: dict[str, Any], split: str, recommended_use: str, exclusion_reason: str = "") -> dict[str, Any]:
    return {
        "dataset_name": record.get("dataset_name", ""),
        "split_recommendation": split,
        "image_path": record.get("image_path", ""),
        "subject_id": record.get("subject_id", ""),
        "finger_id": record.get("finger_id", ""),
        "impression_id": record.get("impression_id", ""),
        "hand": record.get("hand", ""),
        "image_width": record.get("image_width", ""),
        "image_height": record.get("image_height", ""),
        "image_mode": record.get("image_mode", ""),
        "sha256": record.get("sha256", ""),
        "phash": record.get("phash", ""),
        "identity_parse_confidence": record.get("identity_parse_confidence", ""),
        "recommended_use": recommended_use,
        "exclusion_reason": exclusion_reason,
    }


def write_manifests(
    records: list[dict[str, Any]],
    duplicate_summary: dict[str, Any],
    current_train_root: Path,
    current_test_root: Path,
    results_dir: Path,
) -> dict[str, int]:
    manifest_dir = results_dir / "manifests"
    ensure_dir(manifest_dir)
    unsafe_external = set(duplicate_summary.get("unsafe_new_external_paths", []))
    unsafe_any = set(duplicate_summary.get("unsafe_any_paths", []))
    current_train_rows: list[dict] = []
    current_test_rows: list[dict] = []
    external_pretrain_rows: list[dict] = []
    external_ssl_rows: list[dict] = []
    external_supervised_rows: list[dict] = []
    external_validation_rows: list[dict] = []
    excluded_rows: list[dict] = []

    for record in records:
        if not record.get("readable"):
            excluded_rows.append(_manifest_row(record, "excluded", "excluded", "unreadable or corrupt image"))
            continue
        path = record["image_path"]
        if path_is_under(path, current_train_root):
            current_train_rows.append(_manifest_row(record, "current_fvc2004_train", "current_protocol_finetune"))
            continue
        if path_is_under(path, current_test_root):
            current_test_rows.append(_manifest_row(record, "current_fvc2004_test", "final_eval_forbidden", "reserved current FVC2004 test"))
            continue
        if path in unsafe_any:
            reason = "exact or near duplicate of current FVC2004 test"
            excluded_rows.append(_manifest_row(record, "excluded_duplicate", "excluded", reason))
            continue
        if not _is_new_external(record):
            excluded_rows.append(_manifest_row(record, "excluded_non_external", "excluded", "not part of new external pretraining set"))
            continue
        if path in unsafe_external:
            excluded_rows.append(_manifest_row(record, "excluded_duplicate", "excluded", "new external duplicate of FVC2004 test"))
            continue

        identity_key = record.get("finger_id") or record.get("subject_id") or record["image_path"]
        is_validation = bool(record.get("identity_parseable")) and stable_bucket(str(identity_key), 10) == 0
        if record.get("identity_parseable") and record.get("supervised_verification_ready"):
            split = "external_validation" if is_validation else "external_supervised_pretrain"
            row = _manifest_row(record, split, "external_pretrain_supervised")
            if is_validation:
                external_validation_rows.append(row)
            else:
                external_supervised_rows.append(row)
            external_pretrain_rows.append(row)
            external_ssl_rows.append(_manifest_row(record, "external_ssl_pretrain", "external_pretrain_ssl"))
        else:
            row = _manifest_row(record, "external_ssl_pretrain", "external_pretrain_ssl")
            external_ssl_rows.append(row)
            external_pretrain_rows.append(row)

    write_csv(manifest_dir / "fvc2004_current_train_manifest.csv", current_train_rows, MANIFEST_FIELDS)
    write_csv(manifest_dir / "fvc2004_current_test_manifest.csv", current_test_rows, MANIFEST_FIELDS)
    write_csv(manifest_dir / "external_pretrain_manifest.csv", external_pretrain_rows, MANIFEST_FIELDS)
    write_csv(manifest_dir / "external_ssl_manifest.csv", external_ssl_rows, MANIFEST_FIELDS)
    write_csv(manifest_dir / "external_supervised_manifest.csv", external_supervised_rows, MANIFEST_FIELDS)
    write_csv(manifest_dir / "external_validation_manifest.csv", external_validation_rows, MANIFEST_FIELDS)
    write_csv(manifest_dir / "excluded_or_unsafe_manifest.csv", excluded_rows, MANIFEST_FIELDS)
    return {
        "fvc2004_current_train_manifest": len(current_train_rows),
        "fvc2004_current_test_manifest": len(current_test_rows),
        "external_pretrain_manifest": len(external_pretrain_rows),
        "external_ssl_manifest": len(external_ssl_rows),
        "external_supervised_manifest": len(external_supervised_rows),
        "external_validation_manifest": len(external_validation_rows),
        "excluded_or_unsafe_manifest": len(excluded_rows),
    }

