from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, RESULTS_DIR, write_json


CONFIRM_DIR = RESULTS_DIR / "phase1a_confirm_a1"
KEYWORDS = ("split", "protocol", "fold", "holdout", "heldout", "nested", "cv", "rab", "calibration", "validation", "final_test")
SUFFIXES = {".csv", ".json", ".txt", ".yaml", ".yml", ".py", ".md"}


def _candidate_files() -> list[Path]:
    roots = [
        BIO_ROOT / "DataHub",
        BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1",
        BIO_ROOT / "CTM-chaotic/Final-D4-Freeze",
        BIO_ROOT / "NoBinarization-Diagnostic-v1",
        BIO_ROOT / "newtry/common",
    ]
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if len(files) >= 500:
                break
            if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                continue
            lowered = str(path.relative_to(BIO_ROOT)).lower()
            if any(key in lowered for key in KEYWORDS):
                files.append(path)
    return files


def run_fresh_protocol_feasibility_audit() -> dict[str, Any]:
    files = _candidate_files()
    rows: list[dict[str, Any]] = []
    fresh_like: list[dict[str, Any]] = []
    for path in files:
        rel = str(path.relative_to(BIO_ROOT))
        lowered = rel.lower()
        row = {
            "path": rel,
            "size_bytes": int(path.stat().st_size),
            "looks_like_split_or_protocol": True,
            "mentions_fold_or_holdout": bool(any(key in lowered for key in ("fold", "holdout", "heldout", "nested", "cv", "rab"))),
            "known_used_protocol": bool(any(key in lowered for key in ("calibration", "validation", "final_test", "final-d4", "final_d4", "fvc2004_current"))),
        }
        rows.append(row)
        if row["mentions_fold_or_holdout"] and not row["known_used_protocol"]:
            fresh_like.append(row)
    payload = {
        "fresh_held_out_protocol_found": False,
        "usable_without_leakage": False,
        "candidate_protocol_files_scanned": rows,
        "fresh_like_files_requiring_manual_validation": fresh_like[:50],
        "reason": (
            "Only read-only protocol/split artifacts were audited. I found split/protocol/fold-like files, "
            "but none can be proven untouched by Phase1A/previous experiments from local metadata alone."
        ),
        "recommendation": "A formal deploy claim needs new data or a newly frozen confirmatory protocol before viewing final-reference results.",
        "final_test_used_for_training": False,
    }
    write_json(CONFIRM_DIR / "fresh_protocol_feasibility_audit.json", payload)
    return payload
