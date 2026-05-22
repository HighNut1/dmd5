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
NEWTRY_ROOT = BIO_ROOT / "newtry"

CONFIGS_DIR = ROOT / "configs"
MANUSCRIPT_DIR = ROOT / "manuscript"
TABLES_DIR = ROOT / "tables"
FIGURES_DIR = ROOT / "figures_placeholder"
REPORTS_DIR = ROOT / "reports"

FINAL_ROOT = NEWTRY_ROOT / "KOST-CTM-FinalCandidate-v1"
FINAL_RESULTS = FINAL_ROOT / "results"
FINAL_REPORTS = FINAL_ROOT / "reports"
FINAL_PAPER = FINAL_ROOT / "paper_assets"

CLAIM_ROOT = NEWTRY_ROOT / "KOST-CTM-ClaimAudit-v1"
CLAIM_RESULTS = CLAIM_ROOT / "results"
CLAIM_REPORTS = CLAIM_ROOT / "reports"

CANONICAL = {
    "method": "KOST-KG-H2-zNorm-T11",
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

NOTICE = (
    "KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. "
    "Because the final-reference set has already been observed and no fresh held-out "
    "protocol is available, this manuscript draft supports a current-protocol frozen "
    "diagnostic claim, not a formal deploy-ready claim."
)


def ensure_dirs() -> None:
    for path in (CONFIGS_DIR, MANUSCRIPT_DIR, TABLES_DIR, FIGURES_DIR, REPORTS_DIR):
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
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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
    rec: dict[str, Any] = {"found": found, "path": str(path), "critical": critical, "read_only": True}
    if found:
        stat = path.stat()
        rec["size"] = int(stat.st_size)
        rec["sha256"] = sha256_file(path) if path.is_file() else "directory"
    return rec


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows available._"
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    out = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join(out)


def fmt(value: Any, digits: int = 6) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def contains_canonical(text: str, value: float) -> bool:
    needles = {str(value), f"{value:.10f}", f"{value:.6f}"}
    return any(needle in text for needle in needles)


def forbidden_hits(text: str) -> list[dict[str, str]]:
    forbidden = [
        "deploy-ready",
        "production-ready",
        "formally validated",
        "formal security proof",
        "fresh held-out validated",
        "no further validation needed",
    ]
    hits = []
    for term in forbidden:
        for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
            start = max(0, match.start() - 80)
            end = min(len(text), match.end() + 100)
            snippet = text[start:end].replace("\n", " ")
            lower = snippet.lower()
            allowed_negative = (
                term == "deploy-ready"
                and ("not deploy-ready" in lower or "not a formal deploy-ready claim" in lower or "cannot claim deploy-ready" in lower)
            )
            hits.append({"term": term, "snippet": snippet, "allowed_negative": allowed_negative})
    return hits
