"""Build a DB2 confirm freeze package without touching DB2 data."""

from __future__ import annotations

from typing import Any

from . import ROOT, candidate_specs, read_json, write_json, write_text


def run() -> dict[str, Any]:
    selection = read_json(ROOT / "results/week3c_candidate_selection.json")
    ready = bool(selection.get("candidate_ready_to_freeze_for_DB2"))
    candidate = selection.get("dev_selected_candidate")
    spec = next((s for s in candidate_specs() if s.candidate == candidate), None)
    guardrail_path = "newtry/KOST-CTM-Week3B-BaselineRepair-DevProtocol-v1/protocol_confirm_guardrails/db2_confirm_guardrail.json"
    if ready and spec is not None:
        frozen = {
            "frozen_candidate": spec.candidate,
            "score_formula": spec.fusion,
            "norm_formula": spec.norm,
            "threshold_rule": spec.threshold,
            "fitting_data_rule": "fit only on DB2 calibration+validation after one-shot DB2 protocol/manual gate; final split never used for fitting",
            "success_criteria": {
                "reference_EER_lt": 0.070,
                "balanced_le": 0.08,
                "unknown_key_pass": True,
                "stolen_sub7": True,
                "revocation_pass": True,
                "leakage_improved": True,
            },
            "DB2_manual_gate_required": True,
            "DB2_not_evaluated_yet": True,
            "no_changes_allowed_before_DB2": True,
            "source_selection_basis": "DB1 calibration+validation development only",
        }
        write_json(ROOT / "db2_freeze_package/frozen_candidate_for_db2.json", frozen)
        template = {
            "reserved_dataset": "FVC2002_DB2_A",
            "reserved_path": "data/processed/FVC2002/DB2_A",
            "manual_gate_required": True,
            "one_shot_confirm": True,
            "candidate": spec.candidate,
            "do_not_use_DB2_for_tuning": True,
            "do_not_evaluate_until_protocol_is_frozen": True,
        }
        write_json(ROOT / "db2_freeze_package/db2_confirm_protocol_template.json", template)
        package_path = "db2_freeze_package/frozen_candidate_for_db2.json"
        frozen_candidate = spec.candidate
    else:
        frozen = {
            "candidate_ready_to_freeze_for_DB2": False,
            "reason": selection.get("reason"),
            "DB2_remains_untouched": True,
            "DB2_not_evaluated": True,
            "recommended_next": "continue development or move upstream-feature robustness before DB2 confirm",
        }
        write_json(ROOT / "db2_freeze_package/no_candidate_frozen_for_db2.json", frozen)
        package_path = "db2_freeze_package/no_candidate_frozen_for_db2.json"
        frozen_candidate = None
    report = "# DB2 Freeze Package Report\n\n"
    report += f"- DB2 guardrail source: `{guardrail_path}`\n"
    report += "- DB2 image contents read: `false`\n"
    report += "- DB2 evaluated: `false`\n"
    report += f"- Candidate ready to freeze: `{str(ready).lower()}`\n"
    report += f"- Frozen candidate: `{frozen_candidate}`\n"
    report += f"- Package path: `{package_path}`\n"
    write_text(ROOT / "reports/db2_freeze_package_report.md", report)
    payload = {
        "DB2_untouched": True,
        "DB2_evaluated": False,
        "DB2_images_read": False,
        "candidate_ready_to_freeze_for_DB2": ready,
        "frozen_candidate": frozen_candidate,
        "freeze_package_path": package_path,
        "manual_gate_required": True,
    }
    write_json(ROOT / "results/db2_freeze_package_status.json", payload)
    return payload
