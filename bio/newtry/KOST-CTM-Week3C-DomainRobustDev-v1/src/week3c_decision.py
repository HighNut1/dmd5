"""Final Week3C decision."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_csv_dicts, read_json, write_json


def run() -> dict[str, Any]:
    selection = read_json(ROOT / "results/week3c_candidate_selection.json")
    db2 = read_json(ROOT / "results/db2_freeze_package_status.json")
    diag_rows = read_csv_dicts(ROOT / "results/week3c_db1_diagnostic_eval_summary.csv")
    best_diag = diag_rows[0]["candidate"] if diag_rows else None
    ready = bool(selection.get("candidate_ready_to_freeze_for_DB2"))
    if ready:
        recommended_next = "Week3D DB2 frozen confirm after manual gate, with no further candidate or threshold changes."
        ccfb = "DB2 confirm is still required before any CCF-B cross-dataset success framing."
    else:
        recommended_next = "No scoring/threshold candidate is ready for DB2; prioritize upstream feature robustness or a new backbone/local-region direction before confirm."
        ccfb = "CCF-B remains high risk without a new passing confirm and a trusted baseline."
    payload: dict[str, Any] = {
        "dev_selected_candidate": selection.get("dev_selected_candidate"),
        "candidate_ready_to_freeze_for_DB2": ready,
        "ready_for_week3D": ready,
        "db2_untouched": db2.get("DB2_untouched", True),
        "DB1_final_used_for_selection": selection.get("DB1_final_used_for_selection", False),
        "best_db1_diagnostic_candidate": best_diag,
        "recommended_next": recommended_next,
        "CCF_B_implication": ccfb,
        "DB1_used_as_fresh_claim": False,
        "training_run": False,
        "KOST_template_changed": False,
        "KG_wrapper_changed": False,
        "threshold_protocol_changed_after_eval": False,
    }
    write_json(ROOT / "results/week3c_decision.json", payload)
    return payload
