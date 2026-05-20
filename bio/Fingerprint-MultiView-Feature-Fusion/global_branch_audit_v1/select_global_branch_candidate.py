from __future__ import annotations

import math

from load_global_branch_audit_resources import GUARD


def select_candidate(raw_row: dict, ctm_row: dict, security_row: dict, stability_row: dict) -> tuple[dict, dict]:
    reasons = []
    ctm = float(ctm_row.get("global_recomputed_ctm_stolen_key_eer", math.nan))
    summary_reproduced = bool(ctm_row.get("matches_summary_global_signal"))
    raw_pass = bool(raw_row.get("global_gate_pass") and raw_row.get("global_allpairs_pass") and raw_row.get("global_overlap_pass"))
    security_complete = bool(security_row.get("global_security_metrics_complete"))
    security_pass = bool(security_row.get("global_unknown_pass") and security_row.get("global_revocation_pass"))
    stability_complete = bool(stability_row.get("global_stability_metrics_complete"))
    stability_pass = bool(stability_row.get("global_bit_flip_pass"))
    if not summary_reproduced:
        reasons.append("summary_global_signal_not_reproduced")
    if not raw_row.get("global_gate_pass"):
        reasons.append("global_gate_guardrail_failed")
    if not raw_row.get("global_allpairs_pass"):
        reasons.append("global_allpairs_guardrail_failed")
    if not raw_row.get("global_overlap_pass"):
        reasons.append("global_overlap_guardrail_failed")
    if not security_complete:
        reasons.append("security_metrics_incomplete")
    if security_complete and not security_pass:
        reasons.append("security_guardrail_failed")
    if not stability_complete:
        reasons.append("stability_metrics_incomplete")
    if stability_complete and not stability_pass:
        reasons.append("bit_flip_guardrail_failed")
    if math.isnan(ctm):
        reasons.append("ctm_missing")
    exceeds_repr = bool(not math.isnan(ctm) and ctm < GUARD["representation_v1_best_eer"])
    exceeds_ctm_v3 = bool(not math.isnan(ctm) and ctm < GUARD["ctm_aware_retrain_v3_eer"])
    if (
        exceeds_repr
        and raw_pass
        and security_complete
        and security_pass
        and stability_complete
        and stability_pass
        and summary_reproduced
    ):
        role = "strong_global_branch_candidate"
        status = "candidate"
    elif exceeds_ctm_v3 and security_pass and stability_pass and (not raw_pass):
        role = "effective_global_branch_progress"
        status = "candidate"
    elif exceeds_repr or exceeds_ctm_v3:
        if not stability_pass:
            role = "ctm_improved_but_unstable"
        elif not security_complete:
            role = "ctm_improved_but_security_incomplete"
        elif not summary_reproduced:
            role = "summary_signal_not_reproduced"
        else:
            role = "not_candidate"
        status = "diagnostic_only" if role != "not_candidate" else "not_candidate"
    elif not summary_reproduced:
        role = "summary_signal_not_reproduced"
        status = "diagnostic_only"
    else:
        role = "not_candidate"
        status = "not_candidate"
    candidate = {
        "available": True,
        "target_group": "F4_Gated_Fusion_Light_CTM",
        "target_checkpoint": "epoch3",
        "candidate_role": role,
        "candidate_status": status,
        "global_recomputed_ctm_eer": ctm_row.get("global_recomputed_ctm_stolen_key_eer"),
        "global_frozen_ctm_eer": ctm_row.get("global_frozen_ctm_stolen_key_eer"),
        "global_gate_eer": raw_row.get("global_full1024_gate_eer"),
        "global_allpairs_eer": raw_row.get("global_allpairs_eer"),
        "global_overlap": raw_row.get("global_overlap_proxy"),
        "global_unknown": security_row.get("global_unknown_key_eer"),
        "global_revocation": security_row.get("global_revocation"),
        "global_bit_flip_vs_R0": stability_row.get("global_bit_flip_vs_R0"),
        "global_high_conf_bit_flip_020": stability_row.get("global_high_conf_bit_flip_020"),
        "global_z_cosine_vs_R0": stability_row.get("global_z_cosine_vs_R0"),
        "exceeds_main_ctm": ctm_row.get("exceeds_main_ctm"),
        "exceeds_ctm_aware_retrain_v3": ctm_row.get("exceeds_ctm_aware_retrain_v3"),
        "exceeds_representation_v1_best": ctm_row.get("exceeds_representation_v1_best"),
        "matches_summary_global_signal": summary_reproduced,
        "global_gate_pass": raw_row.get("global_gate_pass"),
        "global_allpairs_pass": raw_row.get("global_allpairs_pass"),
        "global_overlap_pass": raw_row.get("global_overlap_pass"),
        "global_unknown_pass": security_row.get("global_unknown_pass"),
        "global_revocation_pass": security_row.get("global_revocation_pass"),
        "global_bit_flip_pass": stability_row.get("global_bit_flip_pass"),
        "guardrail_failed_reasons": ";".join(dict.fromkeys(reasons)),
        "selection_rule": "global branch rechecked with CTM/security/stability/guardrails; fused output ignored for candidate status",
    }
    guardrail = {
        **candidate,
        "raw_guardrails_passed": raw_pass,
        "security_guardrails_passed": bool(security_complete and security_pass),
        "stability_guardrails_passed": bool(stability_complete and stability_pass),
    }
    return candidate, guardrail

