"""Shared helpers for Week5A local/region/backbone audit."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

BIO_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[1]
WEEK4B = BIO_ROOT / "newtry/KOST-CTM-Week4B-LocalRegionFeasibility-v1"
WEEK4A = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1"
WEEK3C = BIO_ROOT / "newtry/KOST-CTM-Week3C-DomainRobustDev-v1"

KEYWORDS = [
    "RAB",
    "RAB-CTM",
    "RAB-Align",
    "Region",
    "region-aware",
    "block-wise",
    "local",
    "patch",
    "multiview",
    "Auxiliary-Enhanced-Global-Representation",
    "Fingerprint-MultiView-Feature-Fusion",
    "RawBinary",
    "Backbone",
    "TailImprove",
    "BQCT",
    "CTM-Aware",
    "StageB",
    "hard",
    "domain",
]


def ensure_dirs() -> None:
    for name in ("src", "configs", "results", "reports", "plans"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", errors="ignore") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(BIO_ROOT))
    except ValueError:
        return str(path)


def file_record(path: Path, role: str, required: bool = False) -> dict[str, Any]:
    return {
        "role": role,
        "path": rel(path),
        "found": path.exists(),
        "missing": not path.exists(),
        "sha256": sha256_file(path),
        "read_only": True,
        "required": required,
    }


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def path_has_any(path: Path, names: Iterable[str]) -> bool:
    return any((path / n).exists() for n in names)


def count_files(path: Path, patterns: Iterable[str]) -> int:
    if not path.exists():
        return 0
    total = 0
    for pat in patterns:
        total += len(list(path.rglob(pat)))
    return total


def find_files(path: Path, patterns: Iterable[str], limit: int = 20) -> list[str]:
    out: list[str] = []
    if not path.exists():
        return out
    for pat in patterns:
        for p in path.rglob(pat):
            if p.is_file():
                out.append(rel(p))
                if len(out) >= limit:
                    return out
    return out


def as_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value in ("", "NaN", "nan", None):
            return default
        return float(value)
    except Exception:
        return default
