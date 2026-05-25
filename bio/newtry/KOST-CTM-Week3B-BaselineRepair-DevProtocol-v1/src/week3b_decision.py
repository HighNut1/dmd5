"""Week3B decision summary."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(replay: dict[str, Any], h1_db1: dict[str, Any], db1: dict[str, Any], db2: dict[str, Any], dev: dict[str, Any]) -> dict[str, Any]:
    if replay.get("status") == "blocked_no_repair_applied":
        status = "blocked"
    elif replay.get("h1_replay_repaired_pass"):
        status = "passed"
    else:
        status = "failed"
    ready = bool(
        db1.get("db1_diagnostic_protocol_ready")
        and db2.get("db2_confirm_guardrail_ready")
        and dev.get("week3c_dev_protocol_ready")
    )
    if status == "passed":
        rec = "Week3C domain-generalization development with trusted H1 DB1 diagnostic baseline."
    elif db2.get("db2_confirm_guardrail_ready") is not True:
        rec = "Stop before development: DB2 guardrail missing."
    else:
        rec = "Week3C can proceed, but CCF-B requires alternative trusted baseline or later H1 repair."
    payload = {
        "h1_repair_status": status,
        "h1_db1_diagnostic_available": h1_db1.get("h1_db1_diagnostic_available") is True,
        "db1_diagnostic_protocol_ready": db1.get("db1_diagnostic_protocol_ready") is True,
        "db2_confirm_guardrail_ready": db2.get("db2_confirm_guardrail_ready") is True,
        "week3c_dev_protocol_ready": dev.get("week3c_dev_protocol_ready") is True,
        "ready_for_week3c": ready,
        "recommended_next": rec,
        "no_tuning_violation": True,
        "db2_evaluated": False,
    }
    write_json(ROOT / "results/week3b_decision.json", payload)
    return payload

