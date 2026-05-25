"""Shared utilities for the Week1 freeze package.

This package is deliberately write-scoped to KOST-CTM-Week1Freeze-v1 and
read-only toward earlier artifacts.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]


CANONICAL = {
    "reference_EER": 0.0642036125,
    "allpairs": 0.0901580460,
    "final_FAR": 0.0725779967,
    "final_FRR": 0.0714285714,
    "balanced": 0.0720032841,
    "threshold": -2.097459635896624,
    "target_far": 0.010,
    "no_key_NN_top1": 0.033333,
}


METHOD_LOCK_FIELDS = {
    "method_name": "KOST-KG-H2-zNorm-T11",
    "base_candidate": "H2_hadamard_q8_m768",
    "final_candidate": "H2_KG_shuffle_q8",
    "score_variant": "z_norm",
    "threshold_protocol": "T11_znorm_imp_far_0p010",
    "threshold": CANONICAL["threshold"],
    "target_far": CANONICAL["target_far"],
    "cohort_source": "calibration+validation only",
    "storage_wrapper": "key_gated_shuffle_sign",
    "q_bits": 8,
    "transform": "hadamard",
    "M": 768,
}


LOCK_RULES = {
    "no_new_candidate": True,
    "no_new_score_variant": True,
    "no_new_threshold_protocol": True,
    "no_threshold_change": True,
    "no_z_norm_change": True,
    "no_cohort_change": True,
    "no_final_test_tuning": True,
}


FORBIDDEN_CLAIMS = [
    "deploy-ready",
    "production-ready",
    "formal security proof",
    "fully validated on fresh held-out data",
    "no further validation needed",
]


ALLOWED_CAVEATED_PHRASES = [
    "not deploy-ready",
    "cannot claim deploy-ready",
    "do not claim deploy-ready",
    "claiming deploy-ready without fresh validation",
    "deploy claim ready = false",
    "deploy_claim_ready = false",
    "formal deploy claim requires fresh validation",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs() -> None:
    for rel in ("configs", "results", "reports", "protocol_templates", "src"):
        (ROOT / rel).mkdir(parents=True, exist_ok=True)


def rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BIO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    found = path.exists()
    return {
        "role": role,
        "required": required,
        "optional": not required,
        "found": found,
        "missing": not found,
        "path": rel_path(path),
        "sha256": sha256_file(path),
        "read_only": True,
    }


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def markdown_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def has_uncaveated_forbidden_claim(text: str) -> list[str]:
    lowered = text.lower()
    hits: list[str] = []
    for phrase in FORBIDDEN_CLAIMS:
        phrase_l = phrase.lower()
        if phrase_l not in lowered:
            continue
        if phrase_l == "deploy-ready":
            # Report only when every occurrence lacks a nearby negation/caveat.
            uncaveated = False
            start = 0
            while True:
                idx = lowered.find(phrase_l, start)
                if idx == -1:
                    break
                context = lowered[max(0, idx - 60) : idx + len(phrase_l) + 80]
                if not any(ok in context for ok in ALLOWED_CAVEATED_PHRASES):
                    uncaveated = True
                start = idx + len(phrase_l)
            if uncaveated:
                hits.append(phrase)
        else:
            uncaveated = False
            start = 0
            while True:
                idx = lowered.find(phrase_l, start)
                if idx == -1:
                    break
                context = lowered[max(0, idx - 80) : idx + len(phrase_l) + 80]
                negated = (
                    f"no {phrase_l}" in context
                    or f"not {phrase_l}" in context
                    or f"without {phrase_l}" in context
                    or "does not provide" in context
                    or "not claiming" in context
                    or "requires fresh validation" in context
                )
                if not negated:
                    uncaveated = True
                start = idx + len(phrase_l)
            if uncaveated:
                hits.append(phrase)
    return sorted(set(hits))
