"""Pre-register Week5B smoke training groups before training."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


GROUPS = [
    {
        "group": "G0_no_train_replay",
        "training": False,
        "init": "selected initialization replay",
        "trainable": "none",
        "steps": 0,
        "lr": 0.0,
        "data": "DB1 diagnostic replay only",
        "no_db1_final_for_loss": True,
    },
    {
        "group": "G1_head_only_micro",
        "training": True,
        "init": "best available H1/G2/global checkpoint or feature-level replay",
        "trainable": "hash head only",
        "steps": 20,
        "lr": 1e-6,
        "data": "current + DB1 calibration/validation when available",
        "no_db1_final_for_loss": True,
    },
    {
        "group": "G2_layer4_head_micro",
        "training": True,
        "init": "best available H1/G2/global checkpoint or feature-level replay",
        "trainable": "layer4 proxy + hash head",
        "steps": 20,
        "lr": 5e-7,
        "data": "current + DB1 calibration/validation when available",
        "no_db1_final_for_loss": True,
    },
    {
        "group": "G3_aux_global_micro",
        "training": True,
        "init": "best auxiliary/global checkpoint if loadable",
        "trainable": "global branch head or aux-compatible head",
        "steps": 20,
        "lr": 5e-7,
        "data": "current + DB1 calibration/validation when available",
        "no_db1_final_for_loss": True,
    },
    {
        "group": "G4_domain_adapt_head_micro",
        "training": True,
        "init": "selected initialization replay",
        "trainable": "normalization/adaptation head only",
        "steps": 20,
        "lr": 1e-6,
        "data": "current + DB1 calibration/validation when available",
        "no_db1_final_for_loss": True,
    },
]


def run(max_steps: int) -> dict[str, Any]:
    groups = []
    for row in GROUPS:
        item = dict(row)
        if item["training"]:
            item["steps"] = min(int(item["steps"]), int(max_steps))
        groups.append(item)
    payload = {
        "registry_written_before_training": True,
        "no_unregistered_groups_allowed": True,
        "no_DB2": True,
        "DB1_final_used_for_loss": False,
        "groups": groups,
    }
    write_json(ROOT / "results/pre_registered_week5b_training_groups.json", payload)
    return payload
