from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_map(rows: list[dict[str, str]], label_name: str) -> tuple[dict[str, int], list[dict[str, Any]]]:
    fingers = sorted({row.get("global_finger_id", "") for row in rows if row.get("global_finger_id")})
    mapping = {finger: idx for idx, finger in enumerate(fingers)}
    counts = {finger: 0 for finger in fingers}
    first: dict[str, dict[str, str]] = {}
    for row in rows:
        finger = row.get("global_finger_id", "")
        if finger in mapping:
            counts[finger] += 1
            first.setdefault(finger, row)
    out_rows: list[dict[str, Any]] = []
    for finger, local_label in mapping.items():
        sample = first[finger]
        out_rows.append(
            {
                "global_finger_id": finger,
                label_name: local_label,
                "num_images": counts[finger],
                "dataset_name": sample.get("dataset_name", ""),
                "local_finger_id": sample.get("local_finger_id", ""),
                "global_label_int": sample.get("global_label_int", ""),
            }
        )
    return mapping, out_rows


def _audit_map(mapping: dict[str, int], expected: int | tuple[int, int], name: str) -> dict[str, Any]:
    labels = list(mapping.values())
    if isinstance(expected, tuple):
        expected_ok = expected[0] <= len(mapping) <= expected[1]
        expected_text: Any = list(expected)
    else:
        expected_ok = len(mapping) == expected
        expected_text = expected
    return {
        "name": name,
        "num_classes": len(mapping),
        "expected_num_classes": expected_text,
        "label_min": min(labels) if labels else None,
        "label_max": max(labels) if labels else None,
        "labels_contiguous": labels == list(range(len(labels))),
        "expected_class_count_ok": expected_ok,
        "ce_label_source": "split-local remap from global_finger_id",
        "global_label_int_used_for_ce": False,
    }


def build_label_remaps(config: dict[str, Any]) -> dict[str, Any]:
    results_dir = Path(config["experiment_root"]) / "results"
    external_train_rows = read_csv_rows(Path(config["external_train_manifest"]))
    external_val_rows = read_csv_rows(Path(config["external_val_manifest"]))
    fvc_rows = read_csv_rows(Path(config["fvc2004_train_manifest"]))
    external_mapping, external_rows = _build_map(external_train_rows + external_val_rows, "external_local_label")
    fvc_mapping, fvc_map_rows = _build_map(fvc_rows, "fvc2004_local_label")
    write_csv(
        results_dir / "external_label_remap.csv",
        external_rows,
        ["global_finger_id", "external_local_label", "num_images", "dataset_name", "local_finger_id", "global_label_int"],
    )
    write_csv(
        results_dir / "fvc2004_label_remap.csv",
        fvc_map_rows,
        ["global_finger_id", "fvc2004_local_label", "num_images", "dataset_name", "local_finger_id", "global_label_int"],
    )
    external_audit = _audit_map(external_mapping, (340, 360), "external_supervised")
    fvc_audit = _audit_map(fvc_mapping, 70, "fvc2004_finetune")
    train_fingers = {row.get("global_finger_id", "") for row in external_train_rows if row.get("global_finger_id")}
    val_fingers = {row.get("global_finger_id", "") for row in external_val_rows if row.get("global_finger_id")}
    audit = {
        "external": external_audit,
        "fvc2004": fvc_audit,
        "external_train_num_classes": len(train_fingers),
        "external_val_num_classes": len(val_fingers),
        "external_train_val_shared_label_map": True,
        "external_train_val_class_overlap": len(train_fingers & val_fingers),
        "metadata_preserved_fields": ["global_label_int", "global_finger_id", "local_finger_id", "dataset_name"],
        "ce_uses_local_labels_only": True,
        "global_label_int_used_for_ce": False,
        "gate_passed": bool(
            external_audit["labels_contiguous"]
            and external_audit["expected_class_count_ok"]
            and fvc_audit["labels_contiguous"]
            and fvc_audit["expected_class_count_ok"]
        ),
    }
    write_json(results_dir / "label_remap_audit.json", audit)
    return {
        "external_mapping": external_mapping,
        "fvc2004_mapping": fvc_mapping,
        "audit": audit,
    }
