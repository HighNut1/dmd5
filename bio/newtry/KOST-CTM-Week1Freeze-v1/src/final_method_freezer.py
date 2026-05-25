"""Freeze the final method identity, metrics, and lock rules."""

from __future__ import annotations

from typing import Any

from . import CANONICAL, LOCK_RULES, METHOD_LOCK_FIELDS, ROOT, markdown_table, now_iso, write_json, write_text


def build_lock() -> dict[str, Any]:
    return {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "freeze_type": "submission_version_method_lock",
        "method": dict(METHOD_LOCK_FIELDS),
        "canonical_current_protocol_metrics": {
            "reference_EER": CANONICAL["reference_EER"],
            "allpairs": CANONICAL["allpairs"],
            "final_FAR": CANONICAL["final_FAR"],
            "final_FRR": CANONICAL["final_FRR"],
            "balanced": CANONICAL["balanced"],
            "unknown_pass": True,
            "stolen_sub7": True,
            "revocation_pass": True,
            "leakage_improved": True,
            "no_key_NN_top1": CANONICAL["no_key_NN_top1"],
            "threshold_transfer_pass": True,
        },
        "claim_status": {
            "current_protocol_success": True,
            "paper_ready": True,
            "deploy_claim_ready": False,
            "fresh_validation_required": True,
        },
        "lock_rules": dict(LOCK_RULES),
        "non_experiment_scope": {
            "new_experiments_run": False,
            "fresh_validation_run": False,
            "matcher_or_evaluator_run": False,
            "model_training_run": False,
            "candidate_or_protocol_added": False,
        },
    }


def _markdown(lock: dict[str, Any]) -> str:
    method_rows = [(k, v) for k, v in lock["method"].items()]
    metric_rows = [(k, v) for k, v in lock["canonical_current_protocol_metrics"].items()]
    rule_rows = [(k, v) for k, v in lock["lock_rules"].items()]
    return f"""# Final Method Lock

This document freezes the submission-version method. It is a protocol record, not a new experiment.

## Frozen Method

{markdown_table(["Field", "Locked value"], method_rows)}

## Canonical Current-Protocol Metrics

{markdown_table(["Metric", "Locked value"], metric_rows)}

## Claim Status

- current_protocol_success: true
- paper_ready: true
- deploy_claim_ready: false
- fresh_validation_required: true

## Lock Rules

{markdown_table(["Rule", "Locked value"], rule_rows)}

No new candidate, score variant, threshold protocol, threshold value, z_norm cohort, or final-test tuning is permitted under this freeze.
"""


def run() -> dict[str, Any]:
    lock = build_lock()
    write_json(ROOT / "results/final_method_lock.json", lock)
    write_text(ROOT / "reports/final_method_lock.md", _markdown(lock))
    return lock
