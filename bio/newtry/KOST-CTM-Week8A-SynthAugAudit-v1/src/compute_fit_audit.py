"""Estimate local compute fit for synthetic assets."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, write_csv, write_json


def _importability(path: str) -> tuple[bool, str]:
    root = BIO_ROOT / path
    if root.is_file() and root.suffix == ".py":
        candidates = [root]
    elif root.exists():
        candidates = [p for p in root.glob("*.py") if p.name not in {"setup.py", "__init__.py"}]
    else:
        candidates = []
    if not candidates:
        return False, "no top-level python entry found"
    candidate = candidates[0]
    try:
        spec = importlib.util.spec_from_file_location("week8a_probe", candidate)
        if spec is None or spec.loader is None:
            return False, "spec unavailable"
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return True, f"imported {candidate.name}"
    except Exception as exc:
        return False, f"import failed: {exc}"


def run(generator_assets: list[dict[str, Any]], enhancer_assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for kind, assets in [("generator", generator_assets), ("enhancer", enhancer_assets)]:
        for asset in assets:
            importable, reason = _importability(asset["path"])
            weights = bool(asset.get("weights_present"))
            code = bool(asset.get("code_present"))
            smoke_feasible = bool(importable and (weights or kind == "enhancer") and code)
            rows.append(
                {
                    "asset": asset["asset"],
                    "kind": kind,
                    "path": asset["path"],
                    "importability": importable,
                    "gpu_need_estimate": "unknown" if not smoke_feasible else "low_to_medium_for_<=200_samples",
                    "disk_need_estimate": "unknown" if not smoke_feasible else "small_smoke_output_only",
                    "weights_present": weights,
                    "code_present": code,
                    "compute_fit": "pass" if smoke_feasible else "fail",
                    "comments": reason,
                }
            )
    fieldnames = ["asset", "kind", "path", "importability", "gpu_need_estimate", "disk_need_estimate", "weights_present", "code_present", "compute_fit", "comments"]
    write_csv(ROOT / "results/compute_fit_audit.csv", rows, fieldnames)
    write_json(ROOT / "results/compute_fit_audit.json", {"assets": rows, "count": len(rows), "DB2_accessed": False})
    return rows
