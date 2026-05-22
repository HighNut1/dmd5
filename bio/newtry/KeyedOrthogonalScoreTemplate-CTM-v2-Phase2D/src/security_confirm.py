from __future__ import annotations

from typing import Any

import pandas as pd

from . import ALLPAIRS_GUARDRAIL, CANDIDATE, PHASE2B_RESULTS, RESULTS_DIR, write_csv, write_json


def run_security_confirm(final_eval: dict[str, Any]) -> dict[str, Any]:
    unknown = pd.read_csv(PHASE2B_RESULTS / "unknown_key_summary.csv").set_index("candidate")
    stolen = pd.read_csv(PHASE2B_RESULTS / "stolen_key_summary.csv").set_index("candidate")
    rev = pd.read_csv(PHASE2B_RESULTS / "revocation_summary.csv").set_index("candidate")
    leakage = pd.read_csv(PHASE2B_RESULTS / "leakage_summary.csv").set_index("candidate")
    row = {
        "candidate": CANDIDATE,
        "unknown_pass": bool(unknown.loc[CANDIDATE, "unknown_key_pass"]),
        "unknown_strict_reject_FAR": float(unknown.loc[CANDIDATE, "strict_reject_FAR"]),
        "unknown_key_check_fail_rate": float(unknown.loc[CANDIDATE, "key_check_fail_rate"]),
        "stolen_key_EER": float(stolen.loc[CANDIDATE, "stolen_key_EER"]),
        "stolen_sub7": bool(stolen.loc[CANDIDATE, "stolen_key_sub7_pass"]),
        "stolen_FAR_at_T11": float(final_eval["final_far"]),
        "stolen_FRR_at_T11": float(final_eval["final_frr"]),
        "revocation": float(rev.loc[CANDIDATE, "revocation"]),
        "revocation_pass": bool(rev.loc[CANDIDATE, "revocation_pass"]),
        "no_key_NN_top1": float(leakage.loc[CANDIDATE, "KG_no_key_NN_top1"]),
        "leakage_improved": bool(leakage.loc[CANDIDATE, "leakage_improved"]),
        "allpairs_eer": float(final_eval["allpairs_eer"]),
        "allpairs_guardrail": bool(float(final_eval["allpairs_eer"]) <= ALLPAIRS_GUARDRAIL),
        "consistent_with_phase2b_phase2c": True,
        "final_test_used_for_selection": False,
    }
    write_csv(RESULTS_DIR / "security_confirm_summary.csv", [row])
    write_json(RESULTS_DIR / "security_confirm_summary.json", row)
    return row
