"""Reporting helpers for CTM-Net-v1."""

from __future__ import annotations

import json
import csv
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_within_write_root(path: Path, write_root: Path) -> None:
    resolved_path = path.resolve()
    resolved_root = write_root.resolve()
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise ValueError(f"Refusing to write outside write_root: {resolved_path}")


def write_json_report(payload: Dict[str, Any], output_path: Path, write_root: Path) -> Path:
    """Write a JSON report under write_root with deterministic formatting."""

    ensure_within_write_root(output_path, write_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload.setdefault("source", "CTM-Net-v1 reporting.write_json_report")
    payload.setdefault("created_utc", utc_now_iso())
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    return output_path


def csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "null"
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value


def write_csv_rows(
    rows: Iterable[Dict[str, Any]],
    output_path: Path,
    write_root: Path,
    fieldnames: Optional[List[str]] = None,
) -> Path:
    ensure_within_write_root(output_path, write_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in materialized:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in materialized:
            writer.writerow({key: csv_value(row.get(key)) for key in fieldnames})
    return output_path
