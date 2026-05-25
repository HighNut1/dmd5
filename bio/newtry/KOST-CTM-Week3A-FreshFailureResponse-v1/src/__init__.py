"""Helpers for Week3A fresh-failure response package."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
WEEK1 = BIO_ROOT / "newtry/KOST-CTM-Week1Freeze-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK2F = BIO_ROOT / "newtry/KOST-CTM-Week2F-FreshFailureAttribution-v1"
MANUSCRIPT = BIO_ROOT / "newtry/KOST-CTM-ManuscriptPolish-v1"
FINAL = BIO_ROOT / "newtry/KOST-CTM-FinalCandidate-v1"
CLAIM_AUDIT = BIO_ROOT / "newtry/KOST-CTM-ClaimAudit-v1"
FIGURE_PREP = BIO_ROOT / "newtry/KOST-CTM-FigureCitationPrep-v1"

EXPECTED_SPLIT_HASH = "a80f9bafd90c851f96ea18126259943a3b6956c65f385dd107d3c13c7901f679"


def ensure_dirs() -> None:
    for name in ("results", "reports", "manuscript_updates", "protocol_reservations", "roadmaps", "configs"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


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


def file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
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

