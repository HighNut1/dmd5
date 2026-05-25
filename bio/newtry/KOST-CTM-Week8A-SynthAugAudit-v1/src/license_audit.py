"""License/readme audit for local synthetic assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, write_csv, write_json


def _classify(text: str) -> tuple[str, bool, str]:
    low = text.lower()
    if "apache license" in low or "apache-2.0" in low:
        return "apache-2.0", False, "permissive"
    if "mit license" in low or low.strip().startswith("mit"):
        return "mit", False, "permissive"
    if "bsd" in low:
        return "bsd", False, "permissive"
    if "lgpl" in low:
        return "lgpl", False, "copyleft"
    if "gpl" in low:
        return "gpl", False, "copyleft"
    if "cc-by-nc" in low or "non-commercial" in low or "noncommercial" in low or "research only" in low:
        return "research_or_noncommercial", True, "restricted"
    if text:
        return "custom_or_unknown", False, "needs_manual_review"
    return "unspecified", False, "missing_license"


def _read_license(path: str) -> tuple[str, str]:
    root = BIO_ROOT / path
    if root.is_file():
        root = root.parent
    candidates = []
    if root.exists():
        candidates = [p for p in root.glob("*") if "license" in p.name.lower() or p.name.lower() in {"copying", "notice"}]
        if not candidates:
            candidates = [p for p in root.glob("*") if p.name.lower().startswith("readme")]
    for p in candidates[:1]:
        try:
            return p.name, p.read_text(errors="ignore")[:8000]
        except Exception:
            return p.name, ""
    return "", ""


def run(generator_assets: list[dict[str, Any]], enhancer_assets: list[dict[str, Any]], gate: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for kind, assets in [("generator", generator_assets), ("enhancer", enhancer_assets)]:
        for asset in assets:
            source, text = _read_license(asset["path"])
            status, noncommercial, family = _classify(text)
            gate_pass = bool(
                status in {"apache-2.0", "mit", "bsd"}
                or (noncommercial and gate.get("allow_noncommercial_research_license"))
                or (status in {"unspecified", "custom_or_unknown"} and gate.get("allow_license_unspecified_assets"))
            )
            rows.append(
                {
                    "asset": asset["asset"],
                    "kind": kind,
                    "path": asset["path"],
                    "license_file": source,
                    "license_status": status,
                    "license_family": family,
                    "research_or_noncommercial_restriction": noncommercial,
                    "license_missing": status == "unspecified",
                    "gate_pass": gate_pass,
                    "comments": "not executable unless manual gate permits code/weights/sample generation",
                }
            )
    fieldnames = ["asset", "kind", "path", "license_file", "license_status", "license_family", "research_or_noncommercial_restriction", "license_missing", "gate_pass", "comments"]
    write_csv(ROOT / "results/license_audit.csv", rows, fieldnames)
    write_json(ROOT / "results/license_audit.json", {"assets": rows, "count": len(rows), "DB2_accessed": False})
    return rows
