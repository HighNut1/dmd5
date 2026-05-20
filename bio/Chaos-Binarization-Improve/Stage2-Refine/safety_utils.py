from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


MODE_LINE = (
    "CHAOS-BINARIZATION-STAGE2-REFINE MODE: refine C2 chaos binary head with conservative residual, preservation, "
    "far-sign consistency, and hard-negative sampling; "
    "no backbone training; no key-conditioned template; no Final-D4 changes; no old-directory writes."
)

PROJECT_ROOT = Path(
    "/root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage2-Refine"
).resolve()


def assert_inside_project(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    if resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        raise RuntimeError(f"refusing to write outside Stage2-Refine project root: {resolved}")
    return resolved


def ensure_dir(path: str | Path) -> Path:
    resolved = assert_inside_project(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    return value


def write_json(path: str | Path, payload: Any) -> None:
    resolved = assert_inside_project(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: str | Path, payload: str) -> None:
    resolved = assert_inside_project(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(payload, encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    resolved = assert_inside_project(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: str | Path) -> Any:
    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8"))


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def set_no_bytecode() -> None:
    sys.dont_write_bytecode = True


def remove_local_pycache(root: str | Path | None = None) -> list[str]:
    base = PROJECT_ROOT if root is None else assert_inside_project(root)
    removed: list[str] = []
    for item in sorted(base.rglob("__pycache__")):
        if item.is_dir():
            removed.append(str(item))
            shutil.rmtree(item, ignore_errors=True)
    return removed


def list_project_files(root: str | Path | None = None) -> list[str]:
    base = PROJECT_ROOT if root is None else assert_inside_project(root)
    files: list[str] = []
    for path in sorted(base.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files.append(str(path.relative_to(base)))
    return files
