"""Shared helpers for Week8A2-Plus gated revival audit."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

BIO_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[1]
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK3B = BIO_ROOT / "newtry/KOST-CTM-Week3B-BaselineRepair-DevProtocol-v1"
WEEK5A = BIO_ROOT / "newtry/KOST-CTM-Week5A-LocalBackboneAudit-v1"
WEEK5B = BIO_ROOT / "newtry/KOST-CTM-Week5B-BackboneDGSmoke-v1"
WEEK5B2 = BIO_ROOT / "newtry/KOST-CTM-Week5B2-AdapterEffectAudit-v1"
WEEK6B = BIO_ROOT / "newtry/KOST-CTM-Week6B-LocalSupervisedBackbone-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK7B = BIO_ROOT / "newtry/KOST-CTM-Week7B-RMDGPilot-v1"
WEEK8A = BIO_ROOT / "newtry/KOST-CTM-Week8A-SynthAugAudit-v1"
FINAL_CANDIDATE = BIO_ROOT / "newtry/KOST-CTM-FinalCandidate-v1"
CLAIM_AUDIT = BIO_ROOT / "newtry/KOST-CTM-ClaimAudit-v1"
SUBMISSION = BIO_ROOT / "newtry/KOST-CTM-SubmissionAssembly-v1"
AUX = BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1"


def ensure_dirs() -> None:
    for name in ("src", "configs", "results", "reports", "policies", "asset_candidates", "plans"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def _assert_week8a2_write(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside Week8A2 root: {path}") from exc


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BIO_ROOT / path


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(errors="ignore"))
    except json.JSONDecodeError:
        return {} if default is None else default


def write_json(path: Path, payload: Any) -> None:
    _assert_week8a2_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", errors="ignore") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    _assert_week8a2_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_text(path: Path, text: str) -> None:
    _assert_week8a2_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path, role: str, required: bool = False) -> dict[str, Any]:
    return {
        "role": role,
        "path": rel(path),
        "found": path.exists(),
        "missing": not path.exists(),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
        "read_only": True,
        "required": required,
    }


def load_config(path: str | Path) -> dict[str, Any]:
    return read_json(Path(path))


def set_seed(seed: int) -> None:
    random.seed(seed)


def finite_float(value: Any, default: float = math.nan) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def fmt_float(value: Any, digits: int = 6) -> str:
    x = finite_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def yes(value: Any) -> str:
    return "true" if value is True or str(value).lower() == "true" else "false"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|")

    if not rows:
        rows = [["none"] + [""] * (len(headers) - 1)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        padded = list(row) + [""] * max(0, len(headers) - len(row))
        lines.append("| " + " | ".join(cell(x) for x in padded[: len(headers)]) + " |")
    return "\n".join(lines)


def first_row(rows: list[dict[str, Any]], key: str, value: str) -> dict[str, Any]:
    return next((r for r in rows if r.get(key) == value), {})


def gap(value: Any, baseline: Any) -> float:
    a = finite_float(value)
    b = finite_float(baseline)
    return math.nan if not math.isfinite(a) or not math.isfinite(b) else a - b


def skip_path(path: Path, fragments: Iterable[str]) -> bool:
    text = str(path)
    lower = text.lower()
    if "db2_a" in lower or "fvc2002/db2" in lower or "fvc2002\\db2" in lower:
        return True
    return any(fragment and fragment in text for fragment in fragments)
