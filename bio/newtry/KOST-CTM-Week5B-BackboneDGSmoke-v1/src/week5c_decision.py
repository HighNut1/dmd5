"""Week5C decision from smoke analysis."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run(analysis: dict[str, Any]) -> dict[str, Any]:
    if analysis["positive_smoke_signal"]:
        decision = {
            "recommend_week5c_formal_training": True,
            "recommend_more_smoke": False,
            "recommend_pivot": False,
            "next_direction": "Week5C formal Backbone-DG training with pre-registered groups; DB2 remains untouched until confirm",
        }
    elif analysis["weak_signal"]:
        decision = {
            "recommend_week5c_formal_training": False,
            "recommend_more_smoke": True,
            "recommend_pivot": False,
            "next_direction": "one more diagnostic smoke/refine architecture; do not touch DB2",
        }
    else:
        decision = {
            "recommend_week5c_formal_training": False,
            "recommend_more_smoke": False,
            "recommend_pivot": True,
            "next_direction": "pivot to stronger local descriptor/minutiae-aware route or failure-aware paper",
        }
    decision.update({"DB2_remains_untouched": True, "DB1_remains_diagnostic_development": True, "deploy_claim_allowed": False})
    write_json(ROOT / "results/week5c_decision.json", decision)
    write_text(ROOT / "week5c_plan/week5c_decision_note.md", "# Week5C Decision Note\n\n" + decision["next_direction"] + "\n")
    return decision
