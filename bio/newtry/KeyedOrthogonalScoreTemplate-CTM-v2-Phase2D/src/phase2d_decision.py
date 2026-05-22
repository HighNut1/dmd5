from __future__ import annotations

from typing import Any

from . import RESULTS_DIR, write_json


def run_phase2d_decision(
    registry: dict[str, Any],
    score: dict[str, Any],
    znorm: dict[str, Any],
    threshold: dict[str, Any],
    final_eval: dict[str, Any],
    bootstrap: dict[str, Any],
    subgroup: dict[str, Any],
    security: dict[str, Any],
    fresh: dict[str, Any],
) -> dict[str, Any]:
    frozen_confirm = bool(
        registry["registry_written_before_eval"]
        and score["replay_pass"]
        and znorm["znorm_replay_pass"]
        and threshold["threshold_replay_pass"]
        and final_eval["threshold_transfer_pass"]
        and final_eval["allpairs_guardrail_pass"]
        and security["unknown_pass"]
        and security["stolen_sub7"]
        and security["revocation_pass"]
        and security["leakage_improved"]
        and not final_eval["final_test_used_for_threshold"]
        and not registry["final_test_used_for_config_selection"]
    )
    stability = bool(bootstrap["bootstrap_stability_pass"] and not subgroup["major_subgroup_collapse"])
    formal_allowed = bool(frozen_confirm and stability and fresh["fresh_protocol_available"] and fresh["can_form_fresh_confirm_without_leakage"])
    if frozen_confirm and formal_allowed:
        rec = "A. Frozen confirm passes; proceed to fresh held-out/protocol validation."
    elif frozen_confirm and not stability:
        rec = "B. Frozen confirm passes but stability weak; collect more data or harder split."
    elif frozen_confirm:
        rec = "A. Frozen confirm passes; proceed to fresh held-out/protocol validation."
    else:
        rec = "C. Frozen confirm fails; stop threshold tuning on this final."
    payload = {
        "phase2d_frozen_confirm_pass": frozen_confirm,
        "phase2d_stability_pass": stability,
        "formal_deploy_claim_allowed": formal_allowed,
        "recommended_next_phase": rec,
        "final_test_used_for_threshold": False,
        "final_test_used_for_config_selection": False,
        "diagnostic_notice": "KOST Phase2D freezes the diagnostic-success protocol observed in Phase2C. Because final-reference results have already been observed, this run is confirmatory/diagnostic only and cannot by itself establish a formal deploy claim. Formal claim requires fresh held-out data or a previously unobserved frozen protocol.",
    }
    write_json(RESULTS_DIR / "phase2d_decision.json", payload)
    return payload
