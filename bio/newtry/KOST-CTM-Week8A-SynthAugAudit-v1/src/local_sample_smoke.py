"""Gate-controlled local synthetic sample smoke."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json


def run(config: dict[str, Any], gate: dict[str, Any], license_rows: list[dict[str, Any]], compute_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    license_by_path = {r["path"]: r for r in license_rows}
    compute_by_path = {r["path"]: r for r in compute_rows}
    all_paths = sorted(set(license_by_path) | set(compute_by_path))
    if not all_paths:
        rows.append({"asset": "none", "path": "", "gate_status": "no_local_assets", "smoke_run": False, "sample_count": 0, "sanity": "not_run", "notes": "No generator/enhancer asset found."})
    for path in all_paths:
        lic = license_by_path.get(path, {})
        comp = compute_by_path.get(path, {})
        gate_ok = bool(
            gate.get("allow_local_generator_code")
            and gate.get("allow_local_generator_weights")
            and gate.get("allow_local_sample_generation")
            and not gate.get("allow_any_network_download")
            and lic.get("gate_pass")
            and comp.get("compute_fit") == "pass"
        )
        rows.append(
            {
                "asset": lic.get("asset") or comp.get("asset", ""),
                "path": path,
                "gate_status": "gate_pass" if gate_ok else "skipped_by_gate",
                "smoke_run": False,
                "sample_count": 0,
                "sanity": "not_run",
                "notes": "Manual gate does not allow local code/weights/sample generation." if not gate_ok else "Eligible but smoke execution intentionally not implemented for unknown asset API.",
            }
        )
    fieldnames = ["asset", "path", "gate_status", "smoke_run", "sample_count", "sanity", "notes"]
    write_csv(ROOT / "results/local_sample_smoke_summary.csv", rows, fieldnames)
    write_json(ROOT / "results/local_sample_smoke_summary.json", {"assets": rows, "count": len(rows), "DB2_accessed": False})
    return rows
