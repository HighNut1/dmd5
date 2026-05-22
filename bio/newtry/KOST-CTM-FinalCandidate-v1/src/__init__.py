from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


NOTICE = "KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim."

SCHEME_ROOT = Path(__file__).resolve().parents[1]
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent

RESULTS_DIR = SCHEME_ROOT / "results"
REPORTS_DIR = SCHEME_ROOT / "reports"
PAPER_DIR = SCHEME_ROOT / "paper_assets"
SCRIPTS_DIR = SCHEME_ROOT / "scripts"
CONFIGS_DIR = SCHEME_ROOT / "configs"

PHASE2D_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D"
PHASE2D_RESULTS = PHASE2D_ROOT / "results"
PHASE2C_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C"
PHASE2C_RESULTS = PHASE2C_ROOT / "results"
PHASE2B_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B"
PHASE2B_RESULTS = PHASE2B_ROOT / "results"
PHASE2B_TEMPLATES = PHASE2B_ROOT / "templates"
KOST_V1_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1"
KOST_V1_RESULTS = KOST_V1_ROOT / "results"
KOST_V1_TEMPLATES = KOST_V1_ROOT / "templates"

PAIR_ROOT = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache"

METHOD_NAME = "KOST-KG-H2-zNorm-T11"
CANDIDATE = "H2_KG_shuffle_q8"
BASE_CANDIDATE = "H2_hadamard_q8_m768"
SCORE_VARIANT = "z_norm"
THRESHOLD_PROTOCOL = "T11_znorm_imp_far_0p010"
THRESHOLD = -2.097459635896624


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, REPORTS_DIR, PAPER_DIR, SCRIPTS_DIR, CONFIGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            key = str(key)
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path, *, critical: bool = True) -> dict[str, Any]:
    found = path.exists()
    rec: dict[str, Any] = {
        "found": found,
        "path": str(path),
        "critical": critical,
        "read_only": True,
        "final_test_used_for_new_selection": False,
    }
    if found:
        stat = path.stat()
        rec.update({"size": int(stat.st_size), "mtime": stat.st_mtime, "sha256": sha256_file(path) if path.is_file() else "directory"})
    return rec


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def first_row(path: Path) -> dict[str, Any]:
    rows = read_csv(path)
    return rows[0] if rows else {}


def find_row(path: Path, **criteria: Any) -> dict[str, Any]:
    for row in read_csv(path):
        ok = True
        for key, value in criteria.items():
            if str(row.get(key, "")) != str(value):
                ok = False
                break
        if ok:
            return row
    return {}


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
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return default


def fmt(value: Any, digits: int = 6) -> str:
    num = as_float(value, None)
    if num is None:
        return str(value) if value not in (None, "") else "missing"
    return f"{num:.{digits}f}"


def markdown_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    if not rows:
        return "_No rows available._"
    if columns is None:
        columns = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    columns.append(key)
                    seen.add(key)
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join([header, sep, *body])
