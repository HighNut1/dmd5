"""Utilities for KOST-CTM Week2 fresh validation.

All writes are scoped to KOST-CTM-Week2FreshValidation-v1. Earlier project
artifacts are read-only inputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
DATASET_REL = "data/processed/FVC2002/DB1_A"
DATASET_PATH = BIO_ROOT / DATASET_REL
SPLIT_SEED = 20260522

METHODS = [
    "H1_FinalD4_baseline",
    "G2_score_oracle",
    "KOST_v1_H2_hadamard_q8",
    "KOST_KG_H2_zNorm_T11_final",
]

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".wsq"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs() -> None:
    for rel in ("configs", "results", "cache", "embeddings", "pair_tables", "reports", "src"):
        (ROOT / rel).mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        (ROOT / "results" / method).mkdir(parents=True, exist_ok=True)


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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": rel_path(path),
        "found": path.exists(),
        "missing": not path.exists(),
        "required": required,
        "optional": not required,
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


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def markdown_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def safe_float(value: Any) -> float | None:
    if value in ("", None, "NA", "nan"):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def write_skipped_full_outputs(reason: str) -> None:
    """Create explicit skipped status files for outputs that full validation owns."""
    write_json(ROOT / "results/embedding_export_report.json", {"status": "skipped", "reason": reason})
    write_json(ROOT / "results/pair_table_report.json", {"status": "skipped", "reason": reason})
    write_csv(
        ROOT / "results/fresh_eval_summary.csv",
        [
            {
                "method": method,
                "fresh_EER": "NA",
                "allpairs": "NA",
                "FAR_at_threshold": "NA",
                "FRR_at_threshold": "NA",
                "balanced": "NA",
                "notes": reason,
            }
            for method in METHODS
        ],
        ["method", "fresh_EER", "allpairs", "FAR_at_threshold", "FRR_at_threshold", "balanced", "notes"],
    )
    write_csv(ROOT / "results/fresh_security_summary.csv", [], ["metric", "value", "pass", "notes"])
    write_json(ROOT / "results/fresh_security_summary.json", {"status": "skipped", "reason": reason})
    write_json(ROOT / "results/fresh_bootstrap_stability.json", {"status": "skipped", "reason": reason})
    write_csv(ROOT / "results/fresh_bootstrap_stability.csv", [], ["metric", "ci_low", "ci_high", "notes"])
    write_csv(ROOT / "results/fresh_subgroup_stability.csv", [], ["subgroup", "n", "warning", "notes"])
    write_text(ROOT / "reports/fresh_subgroup_stability.md", f"# Fresh Subgroup Stability\n\nSkipped: {reason}")
    write_json(
        ROOT / "results/fresh_validation_decision.json",
        {
            "status": "skipped",
            "reason": reason,
            "primary_success": False,
            "secondary_success": False,
            "failure": False,
            "deploy_claim_allowed": False,
            "no_tuning_performed": True,
        },
    )
    for method in METHODS:
        mdir = ROOT / "results" / method
        mdir.mkdir(parents=True, exist_ok=True)
        write_json(mdir / "fresh_eval.json", {"status": "skipped", "method": method, "reason": reason})
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            write_csv(
                mdir / f"fresh_scores_{split}.csv",
                [],
                ["pair_id", "left_index", "right_index", "label", "score", "split"],
            )
    final_dir = ROOT / "results" / "KOST_KG_H2_zNorm_T11_final"
    write_json(final_dir / "fresh_threshold.json", {"status": "skipped", "reason": reason})
    write_json(final_dir / "fresh_znorm_manifest.json", {"status": "skipped", "reason": reason})
    for name in ("unknown_key_eval", "stolen_key_eval", "revocation_eval", "leakage_eval"):
        write_json(final_dir / f"{name}.json", {"status": "skipped", "reason": reason})
