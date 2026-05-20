from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parent
V06_ROOT = BIO_ROOT / "RAB-CTM-v0_6-StableRegionFusion"
V05_ROOT = BIO_ROOT / "RAB-CTM-v0_5-CalibratedFusion"
RAB_ROOT = BIO_ROOT / "RAB-CTM"

BASELINE_EER = 0.07289326765188835
PREVIOUS_V06_MEAN = 0.05904761904761905
PREVIOUS_V06_STD = 0.031780140406597296


def ensure_dirs() -> None:
    for rel in ["cache", "results", "reports", "configs", "src"]:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)


def guard_output(path: Path) -> Path:
    path = Path(path)
    resolved = path.resolve()
    if ROOT.resolve() not in [resolved, *resolved.parents]:
        raise ValueError(f"refusing to write outside RAB-Align-v1: {resolved}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, payload: Any) -> None:
    guard_output(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_md(path: Path, text: str) -> None:
    guard_output(path).write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path = guard_output(path)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

