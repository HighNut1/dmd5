"""Freeze package template and package builder."""

from __future__ import annotations

from typing import Any

from . import ROOT, sha256_file, write_json


def write_template(config: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "package_name": "week8c_freeze_package_template",
        "requires": ["experiment_id", "checkpoint_sha256", "config_sha256", "dev_metrics", "db1_diagnostic_metrics", "security_audit", "safety_flags"],
        "candidate_ready_for_db2": False,
        "DB2_accessed": False,
        "P1_initialization_allowed": False,
        "experiments": [e["experiment_id"] for e in registry.get("experiments", [])],
    }
    write_json(ROOT / "freeze_package/freeze_package_template.json", payload)
    return payload


def run(config: dict[str, Any], registry: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    ckpts = []
    for exp in registry.get("experiments", []):
        ckpt = ROOT / "checkpoints" / exp["experiment_id"] / "last.pth"
        if ckpt.exists():
            ckpts.append({"experiment_id": exp["experiment_id"], "checkpoint": str(ckpt.relative_to(ROOT)), "checkpoint_sha256": sha256_file(ckpt)})
    payload = {
        "candidate_ready_for_freeze": decision.get("candidate_ready_for_freeze", False),
        "candidate_ready_for_db2": False,
        "freeze_candidate": decision.get("freeze_candidate", ""),
        "checkpoint_records": ckpts,
        "config_sha256": sha256_file(ROOT / "configs/week8c_acp_kost_config.json"),
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "P1_used_as_initialization": False,
        "deploy_ready_claim": False,
    }
    write_json(ROOT / "freeze_package/week8c_freeze_package.json", payload)
    return payload
