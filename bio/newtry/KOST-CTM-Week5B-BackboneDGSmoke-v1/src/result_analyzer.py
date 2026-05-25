"""Analyze whether smoke signal warrants Week5C."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(config: dict[str, Any], eval_summary: dict[str, Any], security_summary: dict[str, Any]) -> dict[str, Any]:
    rows = eval_summary["rows"]
    g0 = next((r for r in rows if r["group"] == "G0_no_train_replay"), None)
    trained = [r for r in rows if r["group"] != "G0_no_train_replay"]
    best = min(rows, key=lambda r: float(r["db1_diag_balanced"]))
    positive = False
    weak = False
    reason = "no trained group improved beyond the pre-registered smoke threshold"
    if g0:
        for r in trained:
            abs_imp = float(g0["dev_balanced"]) - float(r["dev_balanced"])
            rel_imp = abs_imp / max(float(g0["dev_balanced"]), 1e-12)
            final_imp = float(config.get("c0_db1_final_eer", 0.1241028503)) - float(r["db1_diag_eer"])
            sec_ok = not any(s["group"] == r["group"] and str(s["security_smoke_failure"]) == "True" for s in security_summary["rows"])
            if sec_ok and (abs_imp >= float(config.get("positive_signal_abs", 0.03)) or rel_imp >= float(config.get("positive_signal_rel", 0.10))) and final_imp > 0.005:
                positive = True
                reason = f"{r['group']} exceeded smoke improvement thresholds"
                break
            if sec_ok and (abs_imp > 0 or final_imp > 0):
                weak = True
                reason = "some movement was observed, but it did not clear positive smoke thresholds"
    no_signal = not positive and not weak
    payload = {
        "positive_smoke_signal": positive,
        "weak_signal": weak,
        "no_signal": no_signal,
        "best_group": best["group"],
        "best_db1_diag_balanced": best["db1_diag_balanced"],
        "best_db1_diag_eer": best["db1_diag_eer"],
        "reason": reason,
        "DB1_final_used_for_training": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/week5b_result_analysis.json", payload)
    return payload
