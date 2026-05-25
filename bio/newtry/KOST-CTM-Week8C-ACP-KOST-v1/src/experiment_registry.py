"""Fixed ACP-KOST experiment registry."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json


def _rows(config: dict[str, Any], assets: dict[str, Any]) -> list[dict[str, Any]]:
    max_steps = int(config.get("training", {}).get("max_steps", 2000))
    max_epochs = int(config.get("training", {}).get("max_epochs", 1))
    deepprint = bool(assets.get("deepprint_flx_approved"))
    return [
        {"experiment_id": "E0", "name": "A2 replay baseline", "training": False, "status": "registered", "max_steps": 0, "max_epochs": 0, "uses_a2_init": True, "uses_alignment": False, "uses_local_branch": False, "uses_token_consistency": False, "uses_external_asset": False, "skip_reason": ""},
        {"experiment_id": "E1", "name": "A2 + ACP hash head", "training": True, "status": "registered", "max_steps": max_steps, "max_epochs": max_epochs, "uses_a2_init": True, "uses_alignment": False, "uses_local_branch": False, "uses_token_consistency": False, "uses_external_asset": False, "skip_reason": ""},
        {"experiment_id": "E2", "name": "DeepPrint/flx baseline if approved", "training": bool(deepprint), "status": "registered" if deepprint else "skipped_unapproved_asset", "max_steps": 0 if not deepprint else max_steps, "max_epochs": 0 if not deepprint else max_epochs, "uses_a2_init": False, "uses_alignment": False, "uses_local_branch": False, "uses_token_consistency": False, "uses_external_asset": True, "skip_reason": "" if deepprint else "no approved DeepPrint/flx asset in approved_assets_manifest.json"},
        {"experiment_id": "E3", "name": "ACP + alignment", "training": True, "status": "registered", "max_steps": max_steps, "max_epochs": max_epochs, "uses_a2_init": True, "uses_alignment": True, "uses_local_branch": False, "uses_token_consistency": False, "uses_external_asset": False, "skip_reason": ""},
        {"experiment_id": "E4", "name": "ACP + alignment + local branch", "training": True, "status": "registered", "max_steps": max_steps, "max_epochs": max_epochs, "uses_a2_init": True, "uses_alignment": True, "uses_local_branch": True, "uses_token_consistency": False, "uses_external_asset": False, "skip_reason": ""},
        {"experiment_id": "E5", "name": "ACP + protected-domain token consistency", "training": True, "status": "registered", "max_steps": max_steps, "max_epochs": max_epochs, "uses_a2_init": True, "uses_alignment": True, "uses_local_branch": True, "uses_token_consistency": True, "uses_external_asset": False, "skip_reason": ""},
    ]


def run(config: dict[str, Any], assets: dict[str, Any]) -> dict[str, Any]:
    rows = _rows(config, assets)
    fields = ["experiment_id", "name", "training", "status", "max_steps", "max_epochs", "uses_a2_init", "uses_alignment", "uses_local_branch", "uses_token_consistency", "uses_external_asset", "skip_reason"]
    write_csv(ROOT / "tables/experiment_matrix.csv", rows, fields)
    write_csv(ROOT / "results/experiment_registry.csv", rows, fields)
    payload = {
        "registry_locked": True,
        "no_new_groups_after_results": True,
        "budget_locked": True,
        "no_dynamic_extension": True,
        "experiments": rows,
        "DB2_accessed": False,
        "DB1_final_training": False,
        "DB1_final_selection": False,
    }
    write_json(ROOT / "results/experiment_registry.json", payload)
    return payload
