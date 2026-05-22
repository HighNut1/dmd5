from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
NEWTRY_ROOT = BIO_ROOT / "newtry"

MANUSCRIPT_DIR = ROOT / "manuscript"
TABLES_DIR = ROOT / "tables"
FIGURE_PLAN_DIR = ROOT / "figure_plan"
CITATION_DIR = ROOT / "citation_placeholders"
REPORTS_DIR = ROOT / "reports"
CHECKLIST_DIR = ROOT / "checklist"
CONFIGS_DIR = ROOT / "configs"

DRAFT_ROOT = NEWTRY_ROOT / "KOST-CTM-ManuscriptDraft-v1"
DRAFT_MANUSCRIPT = DRAFT_ROOT / "manuscript" / "kost_ctm_manuscript_draft.md"
DRAFT_TABLES = DRAFT_ROOT / "tables"
DRAFT_REPORTS = DRAFT_ROOT / "reports"

FINAL_ROOT = NEWTRY_ROOT / "KOST-CTM-FinalCandidate-v1"
FINAL_RESULTS = FINAL_ROOT / "results"
FINAL_PAPER = FINAL_ROOT / "paper_assets"
FINAL_REPORTS = FINAL_ROOT / "reports"

CLAIM_ROOT = NEWTRY_ROOT / "KOST-CTM-ClaimAudit-v1"
CLAIM_RESULTS = CLAIM_ROOT / "results"
CLAIM_REPORTS = CLAIM_ROOT / "reports"

CANONICAL = {
    "method": "KOST-KG-H2-zNorm-T11",
    "reference_eer": "0.0642036125",
    "allpairs": "0.0901580460",
    "far": "0.0725779967",
    "frr": "0.0714285714",
    "balanced": "0.0720032841",
    "threshold": "-2.097459635896624",
    "no_key_nn_top1": "0.033333",
}

PREFERRED_TERMS = [
    "KOST-KG-H2-zNorm-T11",
    "key-gated orthogonal score-preserving template",
    "current-protocol frozen diagnostic success",
    "reference EER",
    "frozen diagnostic threshold-transfer pass",
    "strict key/tag rejection",
    "fresh held-out validation required",
]

AVOID_OR_CAVEAT_TERMS = [
    "deploy-ready",
    "production-ready",
    "formal security proof",
    "fully validated",
    "guaranteed secure",
]

FORBIDDEN_CLAIMS = [
    "deploy-ready",
    "production-ready",
    "formal security proof",
    "fully validated on fresh held-out data",
    "no further validation needed",
]


def ensure_dirs() -> None:
    for path in (
        CONFIGS_DIR,
        MANUSCRIPT_DIR,
        TABLES_DIR,
        FIGURE_PLAN_DIR,
        CITATION_DIR,
        REPORTS_DIR,
        CHECKLIST_DIR,
    ):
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


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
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
        values = [str(row.get(column, "")).replace("\n", " ") for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def strip_title(text: str) -> str:
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join(lines[2:]).strip()
    return text.strip()


def count_occurrences(text: str, term: str) -> int:
    return len(re.findall(re.escape(term), text, flags=re.IGNORECASE))


def forbidden_hits(text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for term in FORBIDDEN_CLAIMS:
        for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
            start = max(0, match.start() - 90)
            end = min(len(text), match.end() + 110)
            snippet = text[start:end].replace("\n", " ")
            hits.append(
                {
                    "term": term,
                    "snippet": snippet,
                    "allowed_negative": is_allowed_negative_context(term, snippet),
                }
            )
    return hits


def is_allowed_negative_context(term: str, snippet: str) -> bool:
    lower = snippet.lower()
    if term == "deploy-ready":
        return any(
            phrase in lower
            for phrase in [
                "not deploy-ready",
                "cannot claim deploy-ready",
                "deploy-ready not claimed",
                "formal deploy claim requires fresh validation",
                "not a formal deploy-ready claim",
                "| false | deploy-ready",
                "do not use; say fresh validation is required",
                "formal deploy claim not allowed",
            ]
        )
    return any(
        phrase in lower
        for phrase in [
            "not claimed",
            "not a claim",
            "do not claim",
            "cannot claim",
            "requires fresh validation",
            "no production claim",
            "no formal proof",
            "not a formal security proof",
            "| false | formal security proof",
            "diagnostic security audit, not proof",
            "do not use",
        ]
    )
