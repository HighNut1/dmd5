"""Pre-registered Week7B pilot groups."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(config: dict[str, Any], anchor: dict[str, Any], multiview: dict[str, Any]) -> dict[str, Any]:
    total = int(config["training"].get("target_total_steps", 12000))
    groups = [
        {"group": "P0_week7a_g1_replay", "training": False, "total_steps": 0, "status": "registered", "role": "Week7A G1 replay in Week7B chain"},
        {"group": "P1_legacy_absolute_anchor_replay", "training": False, "total_steps": 0, "status": "registered", "role": "historical absolute anchor"},
        {"group": "P2_g1_base_resume", "training": True, "total_steps": total, "status": "registered", "role": "G1 base resume"},
        {"group": "P3_g1_multiview_resume", "training": True, "total_steps": total, "status": "registered", "role": "G1 resume with repo multiview"},
        {"group": "P4_g1_mixstyle_only_resume", "training": True, "total_steps": total, "status": "registered", "role": "G1 resume with MixStyle only"},
        {"group": "P5_g1_enh_warmstart", "training": True, "total_steps": total, "status": "registered", "role": "G1 resume with enhancement warm-start"},
    ]
    for item in groups:
        if item["group"] == "P1_legacy_absolute_anchor_replay" and anchor.get("anchor_missing"):
            item["status"] = "skipped_missing"
            item["skip_reason"] = anchor.get("reason", "historical anchor missing")
        if item["group"] == "P3_g1_multiview_resume" and not multiview.get("attach_success"):
            item["status"] = "skipped_unavailable"
            item["skip_reason"] = multiview.get("notes", "repo multiview attach audit failed")
    payload = {
        "registry_written_before_training": True,
        "groups": groups,
        "allowed_group_names": [g["group"] for g in groups],
        "unregistered_groups_allowed": False,
        "DB1_final_training": False,
        "DB2_access": False,
    }
    write_json(ROOT / "results/pre_registered_pilot_groups.json", payload)
    return payload
