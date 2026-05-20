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


def build_label_remap(config: dict[str, Any]) -> dict[str, Any]:
    train_manifest = Path(config["train_manifest"])
    results_dir = Path(config["experiment_root"]) / "results"
    rows = read_csv_rows(train_manifest)
    fingers = sorted({row.get("global_finger_id", "") for row in rows if row.get("global_finger_id")})
    mapping = {finger: idx for idx, finger in enumerate(fingers)}
    counts = {finger: 0 for finger in fingers}
    examples: list[dict[str, Any]] = []
    for row in rows:
        finger = row.get("global_finger_id", "")
        if finger in counts:
            counts[finger] += 1
    map_rows = []
    for finger, local_label in mapping.items():
        sample = next(row for row in rows if row.get("global_finger_id") == finger)
        item = {
            "global_finger_id": finger,
            "local_label": local_label,
            "num_images": counts[finger],
            "dataset_name": sample.get("dataset_name", ""),
            "local_finger_id": sample.get("local_finger_id", ""),
            "global_label_int": sample.get("global_label_int", ""),
        }
        map_rows.append(item)
        if len(examples) < 5:
            examples.append(item)
    labels = list(mapping.values())
    payload = {
        "num_train_classes": len(mapping),
        "expected_num_train_classes": 70,
        "label_min": min(labels) if labels else None,
        "label_max": max(labels) if labels else None,
        "labels_contiguous": labels == list(range(len(labels))),
        "source_manifest": str(train_manifest),
        "ce_label_source": "split-local stable remap from global_finger_id",
        "global_label_int_used_for_ce": False,
        "examples": examples,
        "gate_passed": len(mapping) == 70 and labels == list(range(70)),
    }
    write_csv(
        results_dir / "train_label_remap.csv",
        map_rows,
        ["global_finger_id", "local_label", "num_images", "dataset_name", "local_finger_id", "global_label_int"],
    )
    write_json(results_dir / "label_remap_audit.json", payload)
    return {"mapping": mapping, "audit": payload}

