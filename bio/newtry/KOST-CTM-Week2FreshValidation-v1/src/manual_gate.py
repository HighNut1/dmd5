"""Manual confirmation gate for running fresh validation."""

from __future__ import annotations

from typing import Any

from . import DATASET_REL, ROOT, now_iso, read_json, write_json


CONFIRMATION_FILE = ROOT / "configs/manual_fvc2002_db1_confirmation.json"
TEMPLATE_FILE = ROOT / "configs/manual_fvc2002_db1_confirmation_template.json"


TEMPLATE = {
    "dataset_path": DATASET_REL,
    "license_or_usage_confirmed_by_user": False,
    "not_used_for_training_or_tuning_confirmed_by_user": False,
    "permission_to_run_fresh_validation": False,
    "confirmed_by": "",
    "confirmation_time": "",
}


def run() -> dict[str, Any]:
    if not TEMPLATE_FILE.exists():
        write_json(TEMPLATE_FILE, TEMPLATE)
    confirmation = read_json(CONFIRMATION_FILE, None)
    if confirmation is None:
        status = {
            "manual_gate_pass": False,
            "reason": "manual confirmation file is missing; wrote template only",
            "dataset_path": DATASET_REL,
            "license_confirmed": False,
            "freshness_confirmed": False,
            "permission_to_run_fresh_validation": False,
            "fresh_eval_allowed": False,
            "confirmation_file": str(CONFIRMATION_FILE.relative_to(ROOT)),
            "template_file": str(TEMPLATE_FILE.relative_to(ROOT)),
            "checked_at": now_iso(),
        }
        write_json(ROOT / "results/manual_gate_status.json", status)
        return status

    required_true = [
        "license_or_usage_confirmed_by_user",
        "not_used_for_training_or_tuning_confirmed_by_user",
        "permission_to_run_fresh_validation",
    ]
    missing_or_false = [key for key in required_true if confirmation.get(key) is not True]
    path_ok = confirmation.get("dataset_path") == DATASET_REL
    manual_gate_pass = not missing_or_false and path_ok
    reason = "manual gate passed" if manual_gate_pass else "manual confirmation incomplete or dataset path mismatch"
    status = {
        "manual_gate_pass": manual_gate_pass,
        "reason": reason,
        "dataset_path": confirmation.get("dataset_path"),
        "license_confirmed": confirmation.get("license_or_usage_confirmed_by_user") is True,
        "freshness_confirmed": confirmation.get("not_used_for_training_or_tuning_confirmed_by_user") is True,
        "permission_to_run_fresh_validation": confirmation.get("permission_to_run_fresh_validation") is True,
        "fresh_eval_allowed": manual_gate_pass,
        "confirmed_by": confirmation.get("confirmed_by", ""),
        "confirmation_time": confirmation.get("confirmation_time", ""),
        "missing_or_false_fields": missing_or_false,
        "dataset_path_matches_preregistration": path_ok,
        "checked_at": now_iso(),
    }
    write_json(ROOT / "results/manual_gate_status.json", status)
    return status
