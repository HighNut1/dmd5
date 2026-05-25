"""Rank next architecture options."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_json, write_json, write_text


def run() -> dict[str, Any]:
    rab = read_json(ROOT / "results/rab_branch_audit.json")
    aux = read_json(ROOT / "results/auxiliary_global_audit.json")
    mv = read_json(ROOT / "results/multiview_patch_audit.json")
    backbone = read_json(ROOT / "results/backbone_training_audit.json")
    hook = read_json(ROOT / "results/featuremap_hook_feasibility.json")
    options = [
        {
            "option": "Backbone-DG-KOST",
            "rank": 1,
            "reason": "Week4A/4B show score/block rescue is weak; a stronger upstream representation is needed while KOST-KG can remain the protection layer.",
            "expected_benefit": "highest chance to improve DB1 separation before DB2 confirm",
            "risk": "requires new pre-registered training; must protect DB2 from leakage",
            "engineering_feasibility": "medium",
            "CCF_B_potential": "best among technical continuation options if DB2 confirm later passes",
        },
        {
            "option": "AuxLocal-KOST",
            "rank": 2,
            "reason": "Existing aux local branch, patch generator, checkpoints, and diagnostics exist; useful as a Week5B smoke/prototype path.",
            "expected_benefit": "medium if retrained/reworked; existing local EER is weak",
            "risk": "prior local gate EER remains high; token leakage audit needed",
            "engineering_feasibility": "medium-high",
            "CCF_B_potential": "moderate only after new confirm",
        },
        {
            "option": "FeatureMap-KOST",
            "rank": 3,
            "reason": "Conceptually good but no trusted hook/export contract yet.",
            "expected_benefit": "unknown",
            "risk": "preprocessing/projection mismatch",
            "engineering_feasibility": "medium-low",
            "CCF_B_potential": "uncertain",
        },
        {
            "option": "Minutiae/LocalDescriptor-KOST",
            "rank": 4,
            "reason": "Likely better domain robustness but current repo resources are not established.",
            "expected_benefit": "high long-term",
            "risk": "largest implementation cost",
            "engineering_feasibility": "low-medium",
            "CCF_B_potential": "good if implemented and confirmed",
        },
        {
            "option": "RAB-KOST-v2",
            "rank": 5,
            "reason": "RAB has diagnostic EER gains but high variance/new FA/security gaps.",
            "expected_benefit": "low-medium",
            "risk": "known instability",
            "engineering_feasibility": "medium",
            "CCF_B_potential": "low unless redesigned around new backbone",
        },
        {
            "option": "Stop technical development and write failure-aware paper",
            "rank": 6,
            "reason": "Scientifically honest fallback if time is constrained.",
            "expected_benefit": "paper salvage, not performance rescue",
            "risk": "venue ceiling lower",
            "engineering_feasibility": "high",
            "CCF_B_potential": "low-medium depending on framing",
        },
    ]
    payload = {
        "ranking": options,
        "top_recommendation": options[0]["option"],
        "supporting_audits": {
            "rab_worth_continuing": rab.get("worth_continuing"),
            "aux_recommendation": aux.get("recommendation"),
            "multiview_recommendation": mv.get("recommendation"),
            "backbone_recommendation": backbone.get("recommendation"),
            "hook_recommended_layer": hook.get("recommended_layer"),
        },
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/architecture_option_ranking.json", payload)
    text = "# Architecture Option Ranking\n\n"
    text += markdown_table(["rank", "option", "reason", "expected benefit", "risk"], [[r["rank"], r["option"], r["reason"], r["expected_benefit"], r["risk"]] for r in options])
    text += "\n"
    write_text(ROOT / "reports/architecture_option_ranking.md", text)
    return payload
