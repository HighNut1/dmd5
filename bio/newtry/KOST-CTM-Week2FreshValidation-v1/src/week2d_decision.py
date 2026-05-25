"""Week2D final method-specific decision."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json


def run(method_gate: dict[str, Any] | None = None) -> dict[str, Any]:
    method_gate = method_gate or read_json(ROOT / "results/method_specific_exporter_gate.json", {})
    payload = {
        "week2d_method_specific_gate_complete": True,
        "method": method_gate.get("method", "KOST-KG-H2-zNorm-T11"),
        "full_validation_allowed": bool(method_gate.get("full_validation_allowed")),
        "full_validation_blocked": not bool(method_gate.get("full_validation_allowed")),
        "raw_g2_oracle_gate_pass": False,
        "raw_g2_oracle_gate_caveated": True,
        "h1_fresh_baseline_available": bool(method_gate.get("h1_fresh_baseline_available")),
        "h1_fresh_baseline_blocked": bool(method_gate.get("h1_fresh_baseline_blocked")),
        "final_kost_lane_replay_pass": bool(method_gate.get("final_kost_lane_replay_pass")),
        "lower_confidence_manual_gate_required": False,
        "fresh_results_used_for_decision": False,
        "deploy_claim_allowed": False,
        "reason": method_gate.get("reason"),
        "recommended_next": (
            "Run --continue-if-method-gate-allowed to export fresh G2 embeddings and evaluate the frozen final method."
            if method_gate.get("full_validation_allowed")
            else "Do not continue fresh validation until the final KOST method lane gate passes."
        ),
    }
    write_json(ROOT / "results/week2d_decision.json", payload)
    return payload
