from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from safety_utils import BIO_ROOT, RESULTS_DIR, canonical_path_text, read_json, write_csv


KEYWORD_WEIGHTS = {
    "iter2": 60,
    "mix": 50,
    "hardmine": 45,
    "protocol": 25,
    "v1": 20,
    "te_l020": 35,
    "m030": 25,
    "pa05": 20,
    "pb8": 20,
    "lr1e6": 20,
    "best": 10,
    "stage": 5,
    "hashing": 5,
    "model": 5,
    "checkpoint": 5,
    "kc_nct": 20,
    "ctm1024": 15,
    "binstrong": 10,
}


def _priority_score(path: Path, explicit_metadata_paths: set[str]) -> tuple[int, list[str]]:
    text = str(path).lower()
    score = 0
    reasons: list[str] = []
    if canonical_path_text(path) in explicit_metadata_paths:
        score += 10000
        reasons.append("explicit_metadata_checkpoint")
    for keyword, weight in KEYWORD_WEIGHTS.items():
        if keyword in text:
            score += int(weight)
            reasons.append(keyword)
    return score, reasons


def find_checkpoint_candidates(
    search_root: str | Path,
    metadata_audit: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    root = Path(search_root)
    explicit_metadata_paths = {
        canonical_path_text(Path(path))
        for path in (metadata_audit or {}).get("possible_checkpoint_paths_from_metadata", [])
        if str(path).endswith((".pth", ".pt"))
    }
    baseline_candidate = canonical_path_text(BIO_ROOT / "checkpoints" / "best_hashing_model.pth")
    explicit_metadata_paths.add(baseline_candidate)

    rows_by_path: dict[str, dict[str, Any]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".pth", ".pt"}:
            continue
        canonical = canonical_path_text(path)
        stat = path.stat()
        score, reasons = _priority_score(path, explicit_metadata_paths)
        rows_by_path[canonical] = {
            "checkpoint_path": canonical,
            "filename": path.name,
            "parent_dir": str(path.parent),
            "file_size": int(stat.st_size),
            "modified_time": datetime.utcfromtimestamp(stat.st_mtime).isoformat() + "Z",
            "priority_score": int(score),
            "priority_reason": "; ".join(reasons) if reasons else "none",
        }

    if baseline_candidate not in rows_by_path:
        path = Path(baseline_candidate)
        if path.exists():
            stat = path.stat()
            score, reasons = _priority_score(path, explicit_metadata_paths)
            rows_by_path[baseline_candidate] = {
                "checkpoint_path": baseline_candidate,
                "filename": path.name,
                "parent_dir": str(path.parent),
                "file_size": int(stat.st_size),
                "modified_time": datetime.utcfromtimestamp(stat.st_mtime).isoformat() + "Z",
                "priority_score": int(score),
                "priority_reason": "; ".join(reasons) if reasons else "baseline_candidate",
            }

    rows = list(rows_by_path.values())
    rows.sort(key=lambda row: (-int(row["priority_score"]), row["checkpoint_path"]))
    for idx, row in enumerate(rows, start=1):
        row["candidate_rank"] = int(idx)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Find checkpoint candidates for StageB-LoaderAlign.")
    parser.add_argument("--search-root", type=Path, default=BIO_ROOT)
    parser.add_argument("--metadata-audit-json", type=Path, default=RESULTS_DIR / "embedding_metadata_audit.json")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "checkpoint_candidates.csv")
    args = parser.parse_args()
    metadata = read_json(args.metadata_audit_json) if args.metadata_audit_json.exists() else {}
    rows = find_checkpoint_candidates(args.search_root, metadata)
    write_csv(args.output, rows)
    print(f"checkpoint candidates: {len(rows)}")


if __name__ == "__main__":
    main()
