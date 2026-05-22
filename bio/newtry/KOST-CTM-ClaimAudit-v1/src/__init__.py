from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
CONFIGS_DIR = ROOT / "configs"

FINAL_ROOT = BIO_ROOT / "newtry/KOST-CTM-FinalCandidate-v1"
FINAL_RESULTS = FINAL_ROOT / "results"
FINAL_REPORTS = FINAL_ROOT / "reports"
FINAL_PAPER = FINAL_ROOT / "paper_assets"
FINAL_SCRIPTS = FINAL_ROOT / "scripts"
FINAL_CONFIGS = FINAL_ROOT / "configs"

PHASE2D_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D"
PHASE2D_RESULTS = PHASE2D_ROOT / "results"
PHASE2B_RESULTS = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results"
PHASE2C_RESULTS = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results"

CANONICAL = {
    "method_name": "KOST-KG-H2-zNorm-T11",
    "reference_eer": 0.0642036125,
    "allpairs": 0.0901580460,
    "final_far": 0.0725779967,
    "final_frr": 0.0714285714,
    "balanced": 0.0720032841,
    "threshold": -2.097459635896624,
    "threshold_transfer_pass": True,
    "unknown_pass": True,
    "stolen_sub7": True,
    "revocation_pass": True,
    "leakage_improved": True,
    "no_key_nn_top1": 0.033333,
    "formal_deploy_claim_allowed": False,
    "fresh_validation_required": True,
}


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, REPORTS_DIR, CONFIGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path, critical: bool = True) -> dict[str, Any]:
    found = path.exists()
    rec: dict[str, Any] = {
        "found": found,
        "path": str(path),
        "critical": critical,
        "read_only": True,
    }
    if found:
        stat = path.stat()
        rec["size"] = int(stat.st_size)
        rec["sha256"] = sha256_file(path) if path.is_file() else "directory"
    return rec


def as_float(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return default


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(BIO_ROOT))
    except ValueError:
        return str(path)


def text_files(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if path.is_dir():
            out.extend(sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt", ".csv", ".json", ".sh"}))
        elif path.exists():
            out.append(path)
    return out


def contains_number(text: str, value: float, *, digits: int = 6) -> bool:
    needles = {
        f"{value:.10f}",
        f"{value:.9f}",
        f"{value:.6f}",
        f"{value:.{digits}f}",
        str(value),
    }
    return any(needle in text for needle in needles)


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows._"
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join(lines)


def scan_terms(text: str, term: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
        start = max(0, match.start() - 80)
        end = min(len(text), match.end() + 100)
        line_no = text.count("\n", 0, match.start()) + 1
        hits.append((line_no, text[start:end].replace("\n", " ")))
    return hits
