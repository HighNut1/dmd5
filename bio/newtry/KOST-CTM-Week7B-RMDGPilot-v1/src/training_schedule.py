"""Training schedule manifest for Week7B."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(config: dict[str, Any], registry: dict[str, Any], label_audit: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "optimizer": "AdamW",
        "resume_source": "Week7A G1 checkpoint for P0/P2/P4/P5",
        "total_steps_default": int(config["training"].get("target_total_steps", 12000)),
        "eval_every_steps": int(config["training"].get("eval_every_steps", 500)),
        "min_steps_before_early_stop": int(config["training"].get("min_steps_before_early_stop", 3000)),
        "patience_steps": int(config["training"].get("patience_steps", 2000)),
        "arcface_enabled": bool(label_audit.get("arcface_enabled")),
        "loss_policy": "CE/SupCon/pair/local_consistency/quant; P5 enhancement loss only during warm-start",
        "groups": registry.get("groups", []),
        "DB1_final_used_for_training": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/training_schedule_manifest.json", payload)
    return payload
