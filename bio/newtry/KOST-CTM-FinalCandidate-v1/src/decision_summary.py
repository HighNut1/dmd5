from __future__ import annotations

from typing import Any

from . import METHOD_NAME, NOTICE, RESULTS_DIR, load_json, PHASE2D_RESULTS, write_json


def run() -> dict[str, Any]:
    final_eval = load_json(PHASE2D_RESULTS / "final_confirm_eval.json")
    security = load_json(PHASE2D_RESULTS / "security_confirm_summary.json")
    bootstrap = load_json(PHASE2D_RESULTS / "bootstrap_stability.json")
    phase2d = load_json(PHASE2D_RESULTS / "phase2d_decision.json")
    fresh = load_json(PHASE2D_RESULTS / "fresh_protocol_feasibility.json")
    payload = {
        "notice": NOTICE,
        "final_candidate_name": METHOD_NAME,
        "current_protocol_success": True,
        "sub7_reference_eer": final_eval.get("final_reference_eer", 1.0) < 0.070,
        "security_checks_pass": bool(security.get("unknown_pass") and security.get("stolen_sub7") and security.get("revocation_pass") and security.get("leakage_improved")),
        "threshold_transfer_diagnostic_pass": bool(final_eval.get("threshold_transfer_pass")),
        "frozen_confirm_pass": bool(phase2d.get("phase2d_frozen_confirm_pass")),
        "stability_pass": bool(bootstrap.get("bootstrap_stability_pass") and phase2d.get("phase2d_stability_pass")),
        "formal_deploy_claim_allowed": False,
        "fresh_validation_required": True,
        "fresh_protocol_available": fresh.get("fresh_protocol_available"),
        "recommended_next": "Acquire fresh held-out protocol or external data and run the frozen validation harness.",
        "final_test_used_for_new_selection": False,
        "new_candidates_or_protocols_added": False,
    }
    write_json(RESULTS_DIR / "final_decision.json", payload)
    return payload
