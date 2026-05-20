from __future__ import annotations

from pathlib import Path
from typing import Any

from .load_datahub import RESULTS_DIR, read_csv_rows, to_int, write_json


def _labels(rows: list[dict[str, str]]) -> list[int]:
    labels: list[int] = []
    for row in rows:
        label = to_int(row.get("global_label_int"), -1)
        if label >= 0:
            labels.append(label)
    return labels


def _manifest_stats(path: Path) -> dict[str, Any]:
    rows = read_csv_rows(path) if path.exists() else []
    labels = _labels(rows)
    datasets = sorted({row.get("dataset_name", "") for row in rows if row.get("dataset_name")})
    fingers = sorted({row.get("global_finger_id", "") for row in rows if row.get("global_finger_id")})
    return {
        "path": str(path),
        "image_count": len(rows),
        "dataset_names": datasets,
        "unique_global_fingers": len(fingers),
        "unique_labels": len(set(labels)),
        "label_min": min(labels) if labels else None,
        "label_max": max(labels) if labels else None,
        "num_classes_needed_if_using_global_label_int": (max(labels) + 1) if labels else 0,
    }


def audit_label_space(manifests: dict[str, Path]) -> dict[str, Any]:
    train_stats = _manifest_stats(manifests["external_supervised_train_split"])
    val_stats = _manifest_stats(manifests["external_supervised_val_split"])
    train_rows = read_csv_rows(manifests["external_supervised_train_split"])
    val_rows = read_csv_rows(manifests["external_supervised_val_split"])
    train_fingers = {row.get("global_finger_id", "") for row in train_rows if row.get("global_finger_id")}
    val_fingers = {row.get("global_finger_id", "") for row in val_rows if row.get("global_finger_id")}
    train_labels = set(_labels(train_rows))
    val_labels = set(_labels(val_rows))
    supervised_rows = train_rows + val_rows
    supervised_datasets = sorted({row.get("dataset_name", "") for row in supervised_rows if row.get("dataset_name")})
    payload = {
        "external_supervised_train": train_stats,
        "external_supervised_val": val_stats,
        "external_supervised_combined": {
            "image_count": len(supervised_rows),
            "dataset_names": supervised_datasets,
            "unique_global_fingers": len(train_fingers | val_fingers),
            "unique_labels": len(train_labels | val_labels),
            "num_classes_needed_if_using_global_label_int": (max(train_labels | val_labels) + 1) if (train_labels | val_labels) else 0,
            "nist14_in_supervised": "NIST14" in supervised_datasets,
        },
        "train_val_identity_overlap": sorted(train_fingers & val_fingers),
        "train_val_label_overlap_count": len(train_labels & val_labels),
        "label_guidance": {
            "global_label_int_is_cross_dataset_safe": True,
            "subset_splits_may_not_be_contiguous": True,
            "external_supervised_num_classes_for_classifier_if_not_remapping": train_stats["num_classes_needed_if_using_global_label_int"],
            "recommended_training_behavior": "Use a split-local remap for CrossEntropy training, or allocate classifier outputs up to max(global_label_int)+1.",
        },
    }
    write_json(RESULTS_DIR / "label_space_summary.json", payload)
    return payload

