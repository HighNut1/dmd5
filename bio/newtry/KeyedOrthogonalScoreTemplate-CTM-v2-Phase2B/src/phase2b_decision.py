from __future__ import annotations

from typing import Any

import pandas as pd

from . import ALLPAIRS_GUARDRAIL, NO_DROP_KG, RESULTS_DIR, write_json


def run_phase2b_decision() -> dict[str, Any]:
    equiv = pd.read_csv(RESULTS_DIR / "correct_key_equivalence_summary.csv").set_index("candidate")
    unknown = pd.read_csv(RESULTS_DIR / "unknown_key_summary.csv").set_index("candidate")
    leakage = pd.read_csv(RESULTS_DIR / "leakage_summary.csv").set_index("candidate")
    stolen = pd.read_csv(RESULTS_DIR / "stolen_key_summary.csv").set_index("candidate")
    rev = pd.read_csv(RESULTS_DIR / "revocation_summary.csv").set_index("candidate")
    thresh = pd.read_csv(RESULTS_DIR / "threshold_summary.csv").set_index("candidate")
    candidates: list[dict[str, Any]] = []
    for cand in NO_DROP_KG:
        row = {
            "candidate": cand,
            "correct_key_equivalence_pass": bool(equiv.loc[cand, "equivalence_pass"]),
            "final_EER": float(equiv.loc[cand, "KG_EER"]),
            "allpairs": float(equiv.loc[cand, "KG_allpairs"]),
            "stolen_key_sub7_pass": bool(stolen.loc[cand, "stolen_key_sub7_pass"]),
            "unknown_key_pass": bool(unknown.loc[cand, "unknown_key_pass"]),
            "revocation_pass": bool(rev.loc[cand, "revocation_pass"]),
            "leakage_improved": bool(leakage.loc[cand, "leakage_improved"]),
            "threshold_transfer_pass": bool(thresh.loc[cand, "threshold_transfer_pass"]),
        }
        row["key_gated_success"] = bool(
            row["correct_key_equivalence_pass"]
            and row["final_EER"] < 0.070
            and row["allpairs"] <= ALLPAIRS_GUARDRAIL
            and row["stolen_key_sub7_pass"]
            and row["unknown_key_pass"]
            and row["revocation_pass"]
            and row["leakage_improved"]
        )
        candidates.append(row)
    successes = [row for row in candidates if row["key_gated_success"]]
    strong = [row for row in successes if row["threshold_transfer_pass"]]
    if strong:
        recommendation = "A. Proceed to Phase2C threshold refinement is not needed for this diagnostic, but formal confirmation is still required."
        remaining = "formal confirm/fresh held-out protocol"
    elif successes:
        recommendation = "A. Proceed to Phase2C threshold refinement."
        remaining = "threshold transfer remains unresolved"
    elif any(bool(unknown.loc[c, "unknown_key_pass"]) for c in NO_DROP_KG) and not any(bool(leakage.loc[c, "leakage_improved"]) for c in NO_DROP_KG):
        recommendation = "B. Add stronger non-invertible dropout / secure sketch wrapper."
        remaining = "leakage remains high despite strict key reject"
    else:
        recommendation = "B. Add stronger non-invertible dropout / secure sketch wrapper."
        remaining = "key-gated storage did not satisfy the full security/leakage bundle"
    best = min(candidates, key=lambda row: row["final_EER"])["candidate"] if candidates else None
    payload = {
        "scheme": "KOST-CTM-v2-Phase2B",
        "diagnostic_notice": "KOST Phase2B is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen confirm or fresh held-out protocol.",
        "candidate_decisions": candidates,
        "key_gated_success": bool(successes),
        "phase2b_partial_success": bool(successes and not strong),
        "phase2b_strong_success": bool(strong),
        "best_candidate": best,
        "remaining_blocker": remaining,
        "recommended_next_phase": recommendation,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "phase2b_decision.json", payload)
    return payload
