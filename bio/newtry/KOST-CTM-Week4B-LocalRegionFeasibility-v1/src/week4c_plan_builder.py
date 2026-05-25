"""Build the Week4C plan from the feasibility decision."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json, write_text


def run() -> dict[str, Any]:
    decision = read_json(ROOT / "results/week4b_feasibility_decision.json")
    if decision.get("local_region_potential"):
        plan = "Proceed to Week4C local-region KOST candidate development on DB1 development data only. DB2 remains untouched."
        template = {
            "mode": "future_proposal_only",
            "candidate_family": "local_region_KOST",
            "development_data": "DB1 calibration/validation only",
            "DB1_final": "diagnostic_only",
            "DB2": "untouched_confirm_after_freeze",
            "manual_gate_required": True,
        }
    else:
        plan = "Do not freeze a local-region KOST candidate. Pivot toward supervised local/backbone or minutiae-aware protected matcher; alternatively write a failure-aware paper."
        template = {
            "mode": "pivot_plan",
            "candidate_family": None,
            "recommended_direction": decision.get("recommended_next"),
            "DB2": "untouched",
            "candidate_frozen_for_DB2": False,
        }
    text = "# Week4C Local Region Plan\n\n" + plan + "\n\n"
    text += "- DB2 evaluated: `false`\n- DB1 final used for selection: `false`\n- Deploy-ready claim: `false`\n"
    write_text(ROOT / "week4c_plan/week4c_local_region_plan.md", text)
    write_json(ROOT / "week4c_plan/week4c_candidate_template.json", template)
    return {"plan": "week4c_plan/week4c_local_region_plan.md", "template": "week4c_plan/week4c_candidate_template.json"}
