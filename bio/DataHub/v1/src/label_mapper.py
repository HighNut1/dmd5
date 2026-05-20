from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import find_db_name, nonempty, write_csv, write_json


FVC_STEM_RE = re.compile(
    r"^(?P<prefix>[bmt])?(?P<finger>\d{1,4})_(?P<impression>\d{1,2})(?:\(\d+\))?(?:_(?P<variant>orig|aug\d+))?$",
    re.I,
)


def parse_label_fields(row: dict[str, Any], dataset_alias: str, role: str) -> dict[str, Any]:
    image_path = str(row.get("image_path") or row.get("original_image_path") or "")
    stem = Path(image_path).stem
    existing_finger = str(row.get("finger_id", "")).strip()
    existing_impression = str(row.get("impression_id", "")).strip()
    db_name = find_db_name(image_path)
    if dataset_alias == "FVC2004train":
        db_name = "train"
    elif dataset_alias == "FVC2004test":
        db_name = "test"
    elif not db_name:
        db_name = str(row.get("db_name") or "unknown")

    local_finger_id = ""
    impression_id = existing_impression if nonempty(existing_impression) else ""
    confidence = float(row.get("identity_parse_confidence") or 0.0)
    if nonempty(existing_finger):
        local_finger_id = existing_finger.split(":")[-1].zfill(3) if existing_finger.split(":")[-1].isdigit() else existing_finger.split(":")[-1]
    m = FVC_STEM_RE.match(stem)
    if m:
        local_finger_id = m.group("finger").zfill(3)
        if not impression_id:
            impression_id = m.group("impression")
        confidence = max(confidence, 0.9)

    supervised_ready = dataset_alias in {"FVC2002", "FVC2006", "FVC2004train", "FVC2004test"} and bool(local_finger_id)
    if dataset_alias == "NIST14":
        supervised_ready = False
        local_finger_id = ""
        impression_id = ""
        confidence = min(confidence, 0.25)
    global_finger_id = f"{dataset_alias}::{db_name}::{local_finger_id}" if supervised_ready else ""
    return {
        "local_finger_id": local_finger_id,
        "global_finger_id": global_finger_id,
        "impression_id": impression_id,
        "db_name": db_name,
        "identity_parse_confidence": confidence,
        "supervised_ready": supervised_ready,
    }


def build_global_label_map(master_rows: list[dict[str, Any]], manifests_dir: Path) -> tuple[dict[str, int], list[dict[str, Any]]]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in master_rows:
        if not row.get("supervised_ready") or not row.get("global_finger_id"):
            continue
        if row.get("dataset_name") == "NIST14":
            continue
        gid = row["global_finger_id"]
        info = grouped.setdefault(
            gid,
            {
                "global_finger_id": gid,
                "dataset_name": row.get("dataset_name", ""),
                "db_name": row.get("db_name", ""),
                "local_finger_id": row.get("local_finger_id", ""),
                "num_images": 0,
                "recommended_use": row.get("recommended_use", ""),
            },
        )
        info["num_images"] += 1
        uses = set(str(info.get("recommended_use", "")).split("|")) if info.get("recommended_use") else set()
        uses.add(str(row.get("recommended_use", "")))
        info["recommended_use"] = "|".join(sorted(u for u in uses if u))

    label_map: dict[str, int] = {gid: idx for idx, gid in enumerate(sorted(grouped))}
    rows: list[dict[str, Any]] = []
    for gid in sorted(grouped):
        item = dict(grouped[gid])
        item["global_label_int"] = label_map[gid]
        rows.append(item)
    write_json(manifests_dir / "global_label_map.json", {"num_labels": len(label_map), "labels": rows})
    write_csv(
        manifests_dir / "global_label_map.csv",
        rows,
        ["global_label_int", "global_finger_id", "dataset_name", "db_name", "local_finger_id", "num_images", "recommended_use"],
    )
    return label_map, rows

