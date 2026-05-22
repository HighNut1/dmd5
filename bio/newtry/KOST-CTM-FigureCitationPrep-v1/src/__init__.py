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
FIGURES_DIR = ROOT / "figures_specs"
CITATION_DIR = ROOT / "citation_map"
TABLES_CHECKED_DIR = ROOT / "tables_checked"
REPORTS_DIR = ROOT / "reports"
CHECKLIST_DIR = ROOT / "checklist"

POLISH_ROOT = NEWTRY_ROOT / "KOST-CTM-ManuscriptPolish-v1"
POLISH_MANUSCRIPT = POLISH_ROOT / "manuscript" / "kost_ctm_manuscript_polished.md"
POLISH_TABLES = POLISH_ROOT / "tables"
POLISH_FIGURE_PLAN = POLISH_ROOT / "figure_plan"
POLISH_CITATIONS = POLISH_ROOT / "citation_placeholders"
POLISH_CHECKLIST = POLISH_ROOT / "checklist"
POLISH_REPORTS = POLISH_ROOT / "reports"

FINAL_ROOT = NEWTRY_ROOT / "KOST-CTM-FinalCandidate-v1"
FINAL_PAPER = FINAL_ROOT / "paper_assets"
FINAL_RESULTS = FINAL_ROOT / "results"

CLAIM_ROOT = NEWTRY_ROOT / "KOST-CTM-ClaimAudit-v1"
CLAIM_RESULTS = CLAIM_ROOT / "results"
CLAIM_REPORTS = CLAIM_ROOT / "reports"

CANONICAL = {
    "method": "KOST-KG-H2-zNorm-T11",
    "eer": "0.0642036125",
    "allpairs": "0.0901580460",
    "far": "0.0725779967",
    "frr": "0.0714285714",
    "balanced": "0.0720032841",
    "threshold": "-2.097459635896624",
    "no_key_nn_top1": "0.033333",
}

TABLE_FILES = [
    "table_main_performance_with_caption.md",
    "table_security_with_caption.md",
    "table_threshold_with_caption.md",
    "table_ablation_history_with_caption.md",
    "table_claim_matrix_with_caption.md",
]

FORBIDDEN = [
    "deploy-ready",
    "production-ready",
    "formal security proof",
    "fully validated on fresh held-out data",
    "no further validation needed",
]


def ensure_dirs() -> None:
    for path in (CONFIGS_DIR, FIGURES_DIR, CITATION_DIR, TABLES_CHECKED_DIR, REPORTS_DIR, CHECKLIST_DIR):
        path.mkdir(parents=True, exist_ok=True)


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return str(path)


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


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return str(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> str:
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
    return str(path)


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, required: bool = True) -> dict[str, Any]:
    found = path.exists()
    record: dict[str, Any] = {
        "found": found,
        "missing": not found,
        "path": str(path),
        "required": required,
        "read_only": True,
    }
    if found and path.is_file():
        record["sha256"] = sha256_file(path)
        record["size"] = path.stat().st_size
    elif found:
        record["sha256"] = "directory"
    return record


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows available._"
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")).replace("\n", " ") for column in columns) + " |")
    return "\n".join(lines)


def allowed_negative_context(term: str, snippet: str) -> bool:
    lower = snippet.lower()
    if term == "deploy-ready":
        return any(
            phrase in lower
            for phrase in [
                "do not claim deploy-ready",
                "not deploy-ready",
                "cannot claim deploy-ready",
                "deploy-ready not claimed",
                "| false | deploy-ready",
                "formal deploy claim not allowed",
                "no deploy-ready claim",
            ]
        )
    return any(
        phrase in lower
        for phrase in [
            "do not claim",
            "not claimed",
            "not a formal security proof",
            "no formal proof",
            "diagnostic security audit, not proof",
            "| false | formal security proof",
            "no production claim",
        ]
    )


def forbidden_hits(text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for term in FORBIDDEN:
        for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
            start = max(0, match.start() - 90)
            end = min(len(text), match.end() + 110)
            snippet = text[start:end].replace("\n", " ")
            hits.append({"term": term, "snippet": snippet, "allowed_negative": allowed_negative_context(term, snippet)})
    return hits
