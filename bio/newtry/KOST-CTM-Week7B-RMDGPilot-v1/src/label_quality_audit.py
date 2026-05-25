"""Label quality audit for current and DB1 development rows."""

from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Any

from . import ROOT, write_json


def _summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    labels = [str(r.get("finger_key") or r.get("finger_id") or "") for r in rows]
    missing = [x for x in labels if not x or x == "-1"]
    counts = Counter(x for x in labels if x and x != "-1")
    sizes = list(counts.values())
    return {
        "name": name,
        "num_images": len(rows),
        "missing_label_count": len(missing),
        "missing_rate": len(missing) / max(len(rows), 1),
        "unique_class_count": len(counts),
        "min_class_size": min(sizes) if sizes else 0,
        "max_class_size": max(sizes) if sizes else 0,
        "mean_class_size": mean(sizes) if sizes else 0.0,
        "singletons": sum(1 for x in sizes if x == 1),
        "label_quality_ok": bool(len(counts) > 1 and len(missing) == 0 and (min(sizes) if sizes else 0) >= 2),
    }


def run(data_manifest: dict[str, Any]) -> dict[str, Any]:
    current_rows = data_manifest.get("train_rows", []) + data_manifest.get("current_inner_val_rows", [])
    current_rows = [r for r in current_rows if r.get("source") == "current"]
    db1_rows = [r for r in data_manifest.get("train_rows", []) if r.get("source") == "db1"] + data_manifest.get("db1_inner_val_rows", [])
    current = _summary(current_rows, "current")
    db1 = _summary(db1_rows, "db1_dev")
    arcface_enabled = bool(current["label_quality_ok"] and db1["label_quality_ok"])
    payload = {
        "current_label_quality": current,
        "db1_label_quality": db1,
        "arcface_enabled": arcface_enabled,
        "fallback_loss": "CE/SupCon + pair loss" if not arcface_enabled else "",
        "notes": "Labels are development-only; DB1 final labels are not used for training.",
        "DB1_final_used_for_training": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/label_quality_audit.json", payload)
    return payload
