"""Freeze package builder for Week7B."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(selection: dict[str, Any]) -> dict[str, Any]:
    if selection.get("candidate_ready_for_freeze_package"):
        payload = {
            "frozen_candidate": selection.get("dev_selected_group"),
            "selection_basis": "dev-only current_inner + db1_inner, absolute anchor audit",
            "DB2_confirm_not_run": True,
            "manual_gate_required_before_DB2": True,
            "no_deploy_ready_claim": True,
        }
        write_json(ROOT / "freeze_package/frozen_week7b_candidate.json", payload)
        write_json(
            ROOT / "freeze_package/db2_confirm_protocol_template.json",
            {
                "candidate": selection.get("dev_selected_group"),
                "manual_gate_required": True,
                "DB2_must_remain_untouched_until_gate": True,
                "threshold_frozen_from_dev_only": True,
            },
        )
        result = {"freeze_package_written": True, "path": "freeze_package/frozen_week7b_candidate.json", "db2_touched": False, "manual_gate_required": True}
    else:
        payload = {
            "frozen_candidate": "",
            "reason": selection.get("reason", ""),
            "DB2_confirm_not_run": True,
            "manual_gate_required_before_DB2": True,
        }
        write_json(ROOT / "freeze_package/no_candidate_frozen_for_db2.json", payload)
        result = {"freeze_package_written": False, "path": "freeze_package/no_candidate_frozen_for_db2.json", "db2_touched": False, "manual_gate_required": True}
    write_json(ROOT / "results/week7b_freeze_package_summary.json", result)
    return result
