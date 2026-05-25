"""Pre-registered Week7A training groups."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json

GROUPS = [
    {"group": "G0_replay", "training": False, "steps_smoke": 0, "steps_pilot": 0, "losses": "none", "status": "registered"},
    {"group": "G1_rmdg_base", "training": True, "steps_smoke": 2000, "steps_pilot": 20000, "losses": "id/supcon/pair/local_consistency/quant/preserve", "status": "registered"},
    {"group": "G2_rmdg_dg", "training": True, "steps_smoke": 2000, "steps_pilot": 20000, "losses": "G1 + MixStyle + CORAL + optional small GRL", "status": "registered"},
    {"group": "G3_rmdg_enh", "training": True, "steps_smoke": 2000, "steps_pilot": 20000, "losses": "G2 + enhancement auxiliary path", "status": "registered"},
    {"group": "G4_rmdg_minu_proxy", "training": True, "steps_smoke": 2000, "steps_pilot": 25000, "losses": "G2/G3 + seg/orientation/minutiae proxy", "status": "registered"},
    {"group": "G5_teacher_distill_large", "training": True, "steps_smoke": 1500, "steps_pilot": 15000, "losses": "teacher-student if local external weights allowed", "status": "registered"},
]


def run(config: dict[str, Any], gate: dict[str, Any], pseudo: dict[str, Any]) -> dict[str, Any]:
    groups = []
    for group in GROUPS:
        item = dict(group)
        if group["group"] == "G4_rmdg_minu_proxy" and not pseudo.get("pseudo_labels_available"):
            item["status"] = "skipped_unavailable"
            item["skip_reason"] = "pseudo labels unavailable or manual gate off"
        if group["group"] == "G5_teacher_distill_large" and not gate.get("allow_local_external_backbone_weights"):
            item["status"] = "skipped_unavailable"
            item["skip_reason"] = "local external backbone weights unavailable or manual gate off"
        groups.append(item)
    payload = {
        "registry_written_before_training": True,
        "groups": groups,
        "allowed_group_names": [g["group"] for g in groups],
        "unregistered_groups_allowed": False,
        "DB1_final_training": False,
        "DB2_access": False,
    }
    write_json(ROOT / "results/pre_registered_training_groups.json", payload)
    return payload

