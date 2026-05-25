"""Scan existing local/region/aux/backbone branches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, KEYWORDS, ROOT, count_files, rel, write_csv, write_json


def _candidate_dirs() -> list[Path]:
    dirs = []
    for p in BIO_ROOT.iterdir():
        if not p.is_dir() or p.name.startswith("."):
            continue
        low = p.name.lower()
        if any(k.lower() in low for k in KEYWORDS):
            dirs.append(p)
    for parent in [BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion", BIO_ROOT / "RawBinary-Backbone-TailImprove"]:
        if parent.exists():
            for p in parent.iterdir():
                if p.is_dir():
                    dirs.append(p)
    return sorted(set(dirs), key=lambda x: str(x))


def _keywords(path: Path) -> list[str]:
    low = str(path).lower()
    return [k for k in KEYWORDS if k.lower() in low]


def run() -> dict[str, Any]:
    rows = []
    for p in _candidate_dirs():
        has_train = count_files(p, ["train*.py", "*train*.py"]) > 0
        has_eval = count_files(p, ["eval*.py", "*eval*.py"]) > 0
        has_export = count_files(p, ["export*.py", "*export*.py"]) > 0
        ckpts = count_files(p, ["*.pth", "*.pt", "*.ckpt"])
        reports = count_files(p, ["*.md"])
        metrics = count_files(p, ["*.csv", "*.json"])
        relevance = "high" if any(x in p.name.lower() for x in ["rab", "auxiliary", "multiview", "rawbinary", "bqct", "ctm-aware"]) else "medium"
        rows.append(
            {
                "branch_name": p.name,
                "path": rel(p),
                "keywords": ";".join(_keywords(p)),
                "has_train_script": has_train,
                "has_eval_script": has_eval,
                "has_export_script": has_export,
                "has_checkpoint": ckpts > 0,
                "checkpoint_count": ckpts,
                "has_report": reports > 0,
                "report_count": reports,
                "has_metrics": metrics > 0,
                "metric_file_count": metrics,
                "likely_relevance": relevance,
                "notes": "read-only inventory",
            }
        )
    fieldnames = [
        "branch_name",
        "path",
        "keywords",
        "has_train_script",
        "has_eval_script",
        "has_export_script",
        "has_checkpoint",
        "checkpoint_count",
        "has_report",
        "report_count",
        "has_metrics",
        "metric_file_count",
        "likely_relevance",
        "notes",
    ]
    write_csv(ROOT / "results/existing_local_region_branch_inventory.csv", rows, fieldnames)
    payload = {
        "branches_found": len(rows),
        "train_scripts": sum(1 for r in rows if r["has_train_script"]),
        "eval_scripts": sum(1 for r in rows if r["has_eval_script"]),
        "checkpoints": sum(int(r["checkpoint_count"]) for r in rows),
        "reports": sum(int(r["report_count"]) for r in rows),
        "branches": rows,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/existing_local_region_branch_inventory.json", payload)
    return payload
