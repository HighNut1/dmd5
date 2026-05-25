"""Pre-register Week6B candidates before any training."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json

CANDIDATES = [
    {
        "name": "B0_no_train_aux_global_replay",
        "training": False,
        "model": "global branch only",
        "train_steps": 0,
        "loss": "none",
        "init": "auxiliary/global checkpoint if available, otherwise H1/G2 compatible checkpoint",
        "data": "export/eval only",
        "output": "1024-d prebinary",
    },
    {
        "name": "B1_global_supervised_1k",
        "training": True,
        "model": "global branch only",
        "train_steps": 1000,
        "trainable": "hash head + classifier + last block",
        "loss": "identity CE + supervised contrastive + quant margin + preserve current",
        "data": "current + DB1 calibration/validation",
        "output": "1024-d prebinary",
    },
    {
        "name": "B2_local_global_1k",
        "training": True,
        "model": "local/global branch",
        "train_steps": 1000,
        "trainable": "global head + local encoder/fusion + last block",
        "loss": "global loss + local consistency + hard pair contrastive + quant margin",
        "data": "current + DB1 calibration/validation",
        "output": "1024-d prebinary",
    },
    {
        "name": "B3_domain_balanced_1k",
        "training": True,
        "model": "local/global branch with domain-balanced sampler",
        "train_steps": 1000,
        "trainable": "global head + local encoder/fusion + last block",
        "loss": "B2 losses + MMD-lite domain consistency",
        "data": "current + DB1 calibration/validation",
        "output": "1024-d prebinary",
    },
    {
        "name": "B4_active_overlap_aux_1k",
        "training": True,
        "model": "local/global branch with active-overlap stability",
        "train_steps": 1000,
        "trainable": "global head + local encoder/fusion + last block",
        "loss": "B2 losses + active-overlap stability on DB1 cal/val pairs",
        "data": "current + DB1 calibration/validation",
        "output": "1024-d prebinary",
    },
]


def run(config: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "registry_written_before_training": True,
        "candidate_names": [c["name"] for c in CANDIDATES],
        "candidates": CANDIDATES,
        "fixed_constraints": {
            "DB1_final_training": False,
            "DB1_final_threshold_norm_selection": False,
            "DB2_access": False,
            "unregistered_candidates_allowed": False,
            "candidate_selection_basis": "current validation if available + DB1 calibration/validation dev metrics only",
        },
    }
    write_json(ROOT / "results/pre_registered_week6b_candidates.json", payload)
    return payload

