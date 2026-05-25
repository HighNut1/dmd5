"""Build a DB2 freeze package without touching DB2 images."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(config: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    if selection.get("candidate_ready_for_db2_freeze"):
        candidate = selection.get("ready_candidate")
        package = {
            "frozen_candidate": candidate,
            "manual_gate_required": True,
            "DB2_untouched": True,
            "DB2_evaluated": False,
            "threshold_source": "DB1 calibration+validation dev only",
            "confirm_protocol": "one-shot DB2 confirm after manual approval",
        }
        write_json(ROOT / "db2_freeze_package/frozen_week6b_candidate.json", package)
        write_json(
            ROOT / "db2_freeze_package/db2_confirm_protocol_template.json",
            {
                "manual_gate_required": True,
                "do_not_tune_on_DB2": True,
                "candidate": candidate,
                "run_once_after_freeze": True,
            },
        )
        return {"frozen_candidate": candidate, "package_path": "db2_freeze_package/frozen_week6b_candidate.json", "manual_gate_required": True, "DB2_untouched": True}
    package = {
        "frozen_candidate": None,
        "reason": selection.get("reason"),
        "DB2_untouched": True,
        "DB2_evaluated": False,
        "manual_gate_required": True,
    }
    write_json(ROOT / "db2_freeze_package/no_candidate_frozen_for_db2.json", package)
    return {"frozen_candidate": None, "package_path": "db2_freeze_package/no_candidate_frozen_for_db2.json", "manual_gate_required": True, "DB2_untouched": True}

