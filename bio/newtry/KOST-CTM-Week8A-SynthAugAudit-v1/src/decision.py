"""Week8A decision logic."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def _pass_assets(license_rows: list[dict[str, Any]], modality_rows: list[dict[str, Any]], compute_rows: list[dict[str, Any]], smoke_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lic = {r["path"]: r for r in license_rows}
    mod = {r["path"]: r for r in modality_rows}
    comp = {r["path"]: r for r in compute_rows}
    smoke = {r["path"]: r for r in smoke_rows if r.get("path")}
    out = []
    for path, lrow in lic.items():
        mrow = mod.get(path, {})
        crow = comp.get(path, {})
        srow = smoke.get(path, {})
        license_pass = bool(lrow.get("gate_pass"))
        modality_pass = mrow.get("modality_fit") in {"possible", "partial"}
        compute_pass = crow.get("compute_fit") == "pass"
        smoke_pass = srow.get("sanity") in {"sane", "not_run"} and srow.get("gate_status") != "skipped_by_gate"
        if license_pass and modality_pass and compute_pass and smoke_pass:
            out.append({"asset": lrow.get("asset"), "path": path, "license_pass": license_pass, "modality_pass": modality_pass, "compute_pass": compute_pass, "smoke_pass": smoke_pass})
    return out


def run(
    recoverability: dict[str, Any],
    gate: dict[str, Any],
    license_rows: list[dict[str, Any]],
    modality_rows: list[dict[str, Any]],
    compute_rows: list[dict[str, Any]],
    smoke_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    passed = _pass_assets(license_rows, modality_rows, compute_rows, smoke_rows)
    feasible = bool(passed)
    baseline_exists = bool(recoverability.get("recoverable_baseline_exists"))
    if feasible and baseline_exists:
        recommended = "Week8B synth-aug micro-pilot"
    elif feasible and not baseline_exists:
        recommended = "rebuild closest global baseline first, then Week8B"
    else:
        recommended = "failure-aware paper"
    payload = {
        "synth_aug_feasible": feasible,
        "best_asset": passed[0]["asset"] if passed else "",
        "passing_assets": passed,
        "recoverable_baseline_exists": baseline_exists,
        "recoverability_status": recoverability.get("recoverability_status"),
        "manual_gate_allows_sample_generation": bool(gate.get("allow_local_sample_generation")),
        "recommended_next": recommended,
        "db2_accessed": False,
        "db1_final_used_for_training": False,
        "external_download_performed": False,
        "deploy_ready_claim": False,
    }
    write_json(ROOT / "results/week8a_decision.json", payload)
    return payload
