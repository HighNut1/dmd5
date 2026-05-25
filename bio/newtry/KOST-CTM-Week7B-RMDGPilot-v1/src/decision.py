"""Week7B decision."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(selection: dict[str, Any], freeze: dict[str, Any]) -> dict[str, Any]:
    if selection.get("pilot_positive") and selection.get("absolute_progress") is True:
        recommended = "prepare freeze package only; DB2 still untouched"
        stop_or_continue = "continue_to_manual_freeze_review"
    elif selection.get("pilot_positive") and selection.get("absolute_progress") == "unknown":
        recommended = "one more anchor-comparable dev cycle, no DB2"
        stop_or_continue = "continue_anchor_comparison_only"
    else:
        recommended = "stop RMDG current family and pivot to data-centric synthetic augmentation or failure-aware paper"
        stop_or_continue = "stop_current_family"
    payload = {
        "recommended_next": recommended,
        "stop_or_continue": stop_or_continue,
        "ccfb_ready": bool(selection.get("candidate_ready_for_freeze_package")),
        "dev_selected_group": selection.get("dev_selected_group", ""),
        "pilot_positive": selection.get("pilot_positive", False),
        "absolute_progress": selection.get("absolute_progress"),
        "freeze_package_written": freeze.get("freeze_package_written", False),
        "db1_final_used_for_selection": False,
        "db1_final_used_for_training": False,
        "db2_accessed": False,
        "deploy_ready_claim": False,
    }
    write_json(ROOT / "results/week7b_decision.json", payload)
    return payload
