"""Guardrail for reserved FVC2002_DB2_A confirm set."""

from __future__ import annotations

from typing import Any

from . import DB2, ROOT, count_files, write_json, write_text


def run() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "reserved_dataset": "FVC2002_DB2_A",
        "path": "data/processed/FVC2002/DB2_A",
        "file_count_audited_only": count_files(DB2),
        "do_not_evaluate_now": True,
        "do_not_build_split_now_unless_protocol_frozen_immediately_before_confirm": True,
        "manual_gate_required": True,
        "no_development_access": True,
        "no_threshold_or_candidate_tuning_using_DB2": True,
        "future_DB2_run_must_be_one_shot_after_method_freeze": True,
        "DB2_remains_confirm_set": True,
        "db2_confirm_guardrail_ready": True,
        "db2_evaluated": False,
    }
    write_json(ROOT / "protocol_confirm_guardrails/db2_confirm_guardrail.json", payload)
    md = f"""# DB2 Confirm Guardrail

- reserved dataset: FVC2002_DB2_A
- path: data/processed/FVC2002/DB2_A
- file count audited only: {payload['file_count_audited_only']}
- do not evaluate now: true
- do not build split now: true
- manual gate required: true
- no development access: true
- no threshold/candidate tuning using DB2: true
- future DB2 run must be one-shot after method freeze: true
"""
    write_text(ROOT / "reports/db2_confirm_guardrail.md", md)
    return payload

