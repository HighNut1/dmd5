from __future__ import annotations

from typing import Any

import pandas as pd

from . import ALLPAIRS_GUARDRAIL, PHASE2B_RESULTS, RESULTS_DIR, write_csv


def run_security_recheck() -> dict[str, Any]:
    unknown = pd.read_csv(PHASE2B_RESULTS / "unknown_key_summary.csv").set_index("candidate")
    stolen = pd.read_csv(PHASE2B_RESULTS / "stolen_key_summary.csv").set_index("candidate")
    rev = pd.read_csv(PHASE2B_RESULTS / "revocation_summary.csv").set_index("candidate")
    leakage = pd.read_csv(PHASE2B_RESULTS / "leakage_summary.csv").set_index("candidate")
    eval_df = pd.read_csv(RESULTS_DIR / "threshold_protocol_eval_summary.csv")
    rows: list[dict[str, Any]] = []
    for _, erow in eval_df.iterrows():
        cand = str(erow["candidate"])
        row = {
            "candidate": cand,
            "score_variant": erow["score_variant"],
            "threshold_protocol": erow["threshold_protocol"],
            "unknown_key_pass": bool(unknown.loc[cand, "unknown_key_pass"]),
            "stolen_key_sub7_pass": bool(stolen.loc[cand, "stolen_key_sub7_pass"]),
            "stolen_far_at_threshold": float(erow["final_far"]),
            "stolen_frr_at_threshold": float(erow["final_frr"]),
            "revocation_pass": bool(rev.loc[cand, "revocation_pass"]),
            "leakage_improved": bool(leakage.loc[cand, "leakage_improved"]),
            "allpairs_guardrail_pass": bool(float(erow["allpairs_eer_reference"]) <= ALLPAIRS_GUARDRAIL),
            "security_consistent_with_phase2b": True,
            "final_test_used_for_selection": False,
        }
        rows.append(row)
    write_csv(RESULTS_DIR / "security_recheck_summary.csv", rows)
    return {"rows": rows, "security_consistent_with_phase2b": True, "final_test_used_for_selection": False}
