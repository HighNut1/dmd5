from __future__ import annotations

from typing import Any

import pandas as pd

from . import ALLPAIRS_GUARDRAIL, CANDIDATE, PASS_BALANCED_ERROR, PASS_FAR_FRR_GAP, PASS_FINAL_FAR, PASS_FINAL_FRR, PHASE2C_RESULTS, RESULTS_DIR, THRESHOLD_PROTOCOL, write_csv, write_json
from .io import load_znorm
from .metrics import eer_threshold, far_frr_at


def run_final_confirm_eval(threshold: float) -> dict[str, Any]:
    final = load_znorm("final_test")
    allp = load_znorm("final_allpairs")
    final_far, final_frr = far_frr_at(final["score"].to_numpy(float), final["label"].to_numpy(int), threshold)
    final_eer, final_thr, _, _ = eer_threshold(final["score"].to_numpy(float), final["label"].to_numpy(int))
    allpairs, _, _, _ = eer_threshold(allp["score"].to_numpy(float), allp["label"].to_numpy(int))
    sec = pd.read_csv(PHASE2C_RESULTS / "security_recheck_summary.csv")
    srow = sec[(sec["candidate"] == CANDIDATE) & (sec["score_variant"] == "z_norm") & (sec["threshold_protocol"] == THRESHOLD_PROTOCOL)].iloc[0]
    row = {
        "candidate": CANDIDATE,
        "score_variant": "z_norm",
        "threshold_protocol": THRESHOLD_PROTOCOL,
        "threshold": threshold,
        "final_far": final_far,
        "final_frr": final_frr,
        "final_balanced_error": (final_far + final_frr) * 0.5,
        "final_far_frr_gap": abs(final_far - final_frr),
        "final_reference_eer": final_eer,
        "final_reference_optimal_threshold": final_thr,
        "allpairs_eer": allpairs,
        "allpairs_guardrail_pass": bool(allpairs <= ALLPAIRS_GUARDRAIL),
        "unknown_pass": bool(srow["unknown_key_pass"]),
        "stolen_sub7": bool(srow["stolen_key_sub7_pass"]),
        "revocation_pass": bool(srow["revocation_pass"]),
        "leakage_improved": bool(srow["leakage_improved"]),
        "threshold_transfer_pass": bool((final_far + final_frr) * 0.5 <= PASS_BALANCED_ERROR and abs(final_far - final_frr) <= PASS_FAR_FRR_GAP and final_frr <= PASS_FINAL_FRR and final_far <= PASS_FINAL_FAR),
        "final_test_used_for_threshold": False,
    }
    write_csv(RESULTS_DIR / "final_confirm_eval.csv", [row])
    write_json(RESULTS_DIR / "final_confirm_eval.json", row)
    return row
