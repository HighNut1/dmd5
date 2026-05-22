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

CONFIGS_DIR = ROOT / "configs"
PACKAGE_DIR = ROOT / "submission_package"
REPORTS_DIR = ROOT / "reports"

POLISH_ROOT = NEWTRY_ROOT / "KOST-CTM-ManuscriptPolish-v1"
POLISH_MANUSCRIPT = POLISH_ROOT / "manuscript" / "kost_ctm_manuscript_polished.md"
POLISH_TABLES = POLISH_ROOT / "tables"
POLISH_REPORTS = POLISH_ROOT / "reports"

FIGPREP_ROOT = NEWTRY_ROOT / "KOST-CTM-FigureCitationPrep-v1"
FIGPREP_SPECS = FIGPREP_ROOT / "figures_specs"
FIGPREP_FIGURE_PLAN = FIGPREP_ROOT / "figure_plan"
FIGPREP_CITATION_MAP = FIGPREP_ROOT / "citation_map"
FIGPREP_CHECKLIST = FIGPREP_ROOT / "checklist"
FIGPREP_REPORTS = FIGPREP_ROOT / "reports"

FINAL_ROOT = NEWTRY_ROOT / "KOST-CTM-FinalCandidate-v1"
FINAL_RESULTS = FINAL_ROOT / "results"
FINAL_PAPER = FINAL_ROOT / "paper_assets"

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

TABLES = [
    ("Table 1", "Main performance", "table_main_performance_with_caption.md"),
    ("Table 2", "Security diagnostics", "table_security_with_caption.md"),
    ("Table 3", "Threshold transfer", "table_threshold_with_caption.md"),
    ("Table 4", "Failure history / ablation", "table_ablation_history_with_caption.md"),
    ("Table 5", "Claim matrix", "table_claim_matrix_with_caption.md"),
]

FIGURES = [
    ("Figure 1", "Pipeline overview", "KOST-KG pipeline: image -> prebinary z -> u/t/a -> Hadamard q8 KOST -> key-gated storage -> correct-key unwrap -> zNorm/T11."),
    ("Figure 2", "Failure-driven development", "Timeline from H1 and G2 oracle through QCTF, KSP, KOST v1, Phase2B, and final KOST-KG-H2-zNorm-T11."),
    ("Figure 3", "Score geometry preservation", "Conceptual comparison showing QCTF signal loss, KSP geometry loss, and KOST orthogonal score preservation."),
    ("Figure 4", "Key-gated security transition", "Transition from KOST v1 unknown/leakage failure to key-gated strict key/tag rejection and leakage-improvement diagnostics."),
    ("Figure 5", "Threshold transfer", "Raw dev EER failure, raw T4 near miss, and zNorm T11 frozen current-protocol confirmation."),
]

FORBIDDEN = [
    "deploy-ready",
    "production-ready",
    "formal security proof",
    "formal proof",
    "fully validated on fresh held-out data",
    "no further validation needed",
]


def ensure_dirs() -> None:
    for path in (CONFIGS_DIR, PACKAGE_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return str(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def allowed_negative_context(term: str, snippet: str) -> bool:
    lower = snippet.lower()
    if term == "deploy-ready":
        return any(
            phrase in lower
            for phrase in [
                "not deploy-ready",
                "not be presented as deploy-ready",
                "do not claim deploy-ready",
                "no deploy-ready claim",
                "cannot claim deploy-ready",
                "| false | deploy-ready",
                "formal deploy claim not allowed",
                "not deploy-ready use",
            ]
        )
    if term in {"formal proof", "formal security proof"}:
        return any(phrase in lower for phrase in ["not a formal", "do not claim", "no formal", "without claiming"])
    return any(phrase in lower for phrase in ["not claimed", "do not claim", "no production claim", "avoid"])


def forbidden_hits(text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for term in FORBIDDEN:
        for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
            start = max(0, match.start() - 100)
            end = min(len(text), match.end() + 120)
            snippet = text[start:end].replace("\n", " ")
            hits.append({"term": term, "snippet": snippet, "allowed_negative": allowed_negative_context(term, snippet)})
    return hits
