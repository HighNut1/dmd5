"""Week6B decision summary."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(config: dict[str, Any], selection: dict[str, Any], train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    trained = [r for r in train_rows if r.get("status") == "trained"]
    any_signal = False
    for item in selection.get("candidate_audit", []):
        if item.get("dev_balanced", 9.0) < selection.get("baseline_dev_balanced_C0", 0.10864634646962235) + 0.05:
            any_signal = True
    if selection.get("candidate_ready_for_db2_freeze"):
        recommended = "Week6C DB2 frozen confirm after manual gate"
        implication = "potential CCF-B confirm path, not yet confirmed"
    elif any_signal:
        recommended = "Improve architecture or longer pre-registered dev training; no DB2"
        implication = "not CCF-B ready"
    else:
        recommended = "failure-aware paper or external minutiae/local tool route"
        implication = "current local-supervised prototype not CCF-B ready"
    payload = {
        "recommended_next": recommended,
        "CCF_B_implication": implication,
        "training_run": bool(trained),
        "candidate_ready_for_db2_freeze": bool(selection.get("candidate_ready_for_db2_freeze")),
        "DB2_accessed": False,
        "DB2_evaluated": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "deploy_ready_claim": False,
    }
    write_json(ROOT / "results/week6b_decision.json", payload)
    return payload

