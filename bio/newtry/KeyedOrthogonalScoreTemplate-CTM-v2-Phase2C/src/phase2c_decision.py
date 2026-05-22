from __future__ import annotations

from typing import Any

import pandas as pd

from . import PRIMARY_PROTOCOL, RESULTS_DIR, write_json


def run_phase2c_decision() -> dict[str, Any]:
    eval_df = pd.read_csv(RESULTS_DIR / "threshold_protocol_eval_summary.csv")
    sec = pd.read_csv(RESULTS_DIR / "security_recheck_summary.csv")
    merged = eval_df.merge(sec, on=["candidate", "score_variant", "threshold_protocol"], suffixes=("", "_sec"))
    def security_ok(row: pd.Series) -> bool:
        return bool(row["unknown_key_pass"] and row["stolen_key_sub7_pass"] and row["revocation_pass"] and row["leakage_improved"] and row["allpairs_guardrail_pass"])

    h2_primary = merged[(merged["candidate"] == "H2_KG_shuffle_q8") & (merged["score_variant"] == "raw") & (merged["threshold_protocol"] == PRIMARY_PROTOCOL)]
    primary_success = bool(len(h2_primary) == 1 and bool(h2_primary.iloc[0]["threshold_transfer_pass"]) and security_ok(h2_primary.iloc[0]) and float(h2_primary.iloc[0]["final_optimal_eer_reference"]) < 0.070)
    diagnostic = merged[(merged["threshold_transfer_pass"].astype(bool)) & merged.apply(security_ok, axis=1)]
    diagnostic_success = bool(len(diagnostic) > 0)
    if primary_success:
        best = h2_primary.iloc[0].to_dict()
        recommendation = "A. Primary threshold protocol succeeds; proceed to frozen confirm/fresh protocol."
    elif diagnostic_success:
        best = diagnostic.sort_values(["final_balanced_error", "final_far_frr_gap"], ascending=True).iloc[0].to_dict()
        recommendation = "B. Diagnostic threshold protocol succeeds; freeze it and confirm, no deploy claim yet."
    else:
        best = merged.sort_values(["final_balanced_error", "final_far_frr_gap"], ascending=True).iloc[0].to_dict()
        recommendation = "C. Threshold transfer still fails; do not tune final further, build harder dev protocol or collect fresh data."
    no_protocol_below_010 = not bool((merged["final_balanced_error"] <= 0.10).any())
    payload = {
        "scheme": "KOST-CTM-v2-Phase2C",
        "diagnostic_notice": "KOST Phase2C is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen single-candidate confirm or fresh held-out protocol.",
        "phase2c_primary_success": primary_success,
        "phase2c_diagnostic_success": diagnostic_success and not primary_success,
        "phase2c_fail": bool(not primary_success and not diagnostic_success),
        "best_protocol": {
            "candidate": best["candidate"],
            "score_variant": best["score_variant"],
            "threshold_protocol": best["threshold_protocol"],
            "threshold": float(best["threshold"]),
            "final_balanced_error": float(best["final_balanced_error"]),
            "final_far": float(best["final_far"]),
            "final_frr": float(best["final_frr"]),
            "threshold_transfer_pass": bool(best["threshold_transfer_pass"]),
        },
        "can_claim_deploy_ready_now": False,
        "recommended_next_phase": recommendation,
        "no_protocol_reaches_balanced_error_0p10": no_protocol_below_010,
        "final_test_used_for_threshold_selection": False,
    }
    write_json(RESULTS_DIR / "phase2c_decision.json", payload)
    return payload
