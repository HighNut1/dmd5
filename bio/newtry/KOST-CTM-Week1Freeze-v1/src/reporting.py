"""Markdown reporting for Week1Freeze-v1."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_text


def _count_found(records: list[dict[str, Any]], token: str) -> tuple[int, int]:
    subset = [r for r in records if token in r["role"] or r["path"].lower().find(token.lower()) >= 0]
    return sum(1 for r in subset if r["found"]), len(subset)


def write_blocked_report(resource_audit: dict[str, Any]) -> None:
    missing = resource_audit.get("required_missing", [])
    md = f"""# KOST-CTM Week1Freeze-v1 Report

## Blocking Issue

Required resources are missing, so the freeze was not continued.

{markdown_table(["Role", "Path"], [(r["role"], r["path"]) for r in missing])}

No experiments, matchers, evaluators, candidate additions, or threshold protocols were run.
"""
    write_text(ROOT / "reports/week1_freeze_report.md", md)


def run(
    resource_audit: dict[str, Any],
    method_lock: dict[str, Any],
    venue_strategy: dict[str, Any],
    data_inventory: dict[str, Any],
    fresh_protocol: dict[str, Any],
    eval_matrix: dict[str, Any],
    success_criteria: dict[str, Any],
    no_tuning_policy: dict[str, Any],
    artifact_hash_audit: dict[str, Any],
    risk_register: dict[str, Any],
    consistency: dict[str, Any],
) -> dict[str, Any]:
    records = resource_audit.get("records", [])
    candidate_datasets = data_inventory.get("candidate_datasets", [])
    high_risks = risk_register.get("high_risk_items", [])
    decision = {
        "week1_freeze_complete": bool(consistency.get("freeze_complete")),
        "fresh_protocol_available": bool(fresh_protocol.get("fresh_protocol_available")),
        "external_data_required": bool(fresh_protocol.get("external_data_required")),
        "ready_for_fresh_validation": bool(consistency.get("ready_for_fresh_validation")),
        "ready_for_submission_without_fresh": False,
        "recommended_next": "Manually confirm dataset freshness/licensing, then run the frozen fresh validation harness without tuning.",
    }
    md = f"""# KOST-CTM Week1Freeze-v1 Report

## A. Final Method Lock

- method: {method_lock["method"]["method_name"]}
- candidate: {method_lock["method"]["final_candidate"]}
- score variant: {method_lock["method"]["score_variant"]}
- threshold protocol: {method_lock["method"]["threshold_protocol"]}
- threshold: {method_lock["method"]["threshold"]}
- deploy_claim_ready: false
- fresh_validation_required: true

## B. Venue Strategy

Primary strategy: Computers & Security. Secondary strategy: Pattern Recognition. Conference backups: ACSAC and ESORICS. Stretch target: IEEE TIFS.

This is a strategy only; it does not claim that the current version already satisfies any venue.

## C. Data Inventory

- candidate dataset rows: {len(candidate_datasets)}
- clearly unused local candidates: {len(data_inventory.get("clearly_unused_candidates", []))}
- matching/eval run: false

## D. Fresh Protocol Pre-registration

- protocol_id: {fresh_protocol["protocol_id"]}
- dataset: {fresh_protocol["dataset"]["dataset_id"]}
- fresh_protocol_available: {str(fresh_protocol["fresh_protocol_available"]).lower()}
- external_data_required: {str(fresh_protocol["external_data_required"]).lower()}
- preregistered_before_eval: true

## E. Fresh Evaluation Matrix

Required rows: {", ".join(r["method"] for r in eval_matrix["required_rows"])}

Optional rows: {", ".join(r["method"] for r in eval_matrix["optional_rows"])}

## F. Success Criteria

- primary fresh_reference_EER < 0.070
- threshold balanced <= 0.08
- unknown/stolen/revocation/leakage guardrails must pass
- final/fresh data cannot be used for selection

## G. No-tuning Policy

- no_new_candidate: true
- no_new_threshold: true
- no_z_norm_change: true
- no_final_or_fresh_tuning: true
- policy_written: {str(no_tuning_policy["policy_written"]).lower()}

## H. Artifact Hash Audit

- old artifacts hashed: {len(artifact_hash_audit.get("old_artifact_hashes", []))}
- Week1 source/config hashes: {len(artifact_hash_audit.get("week1_source_hashes", []))}
- experiments run: false

## I. Risk Register

{markdown_table(["Risk", "Severity", "Mitigation"], [(r["risk"], r["severity"], r["mitigation"]) for r in high_risks])}

## J. Decision

- week1_freeze_complete: {str(decision["week1_freeze_complete"]).lower()}
- fresh_protocol_available: {str(decision["fresh_protocol_available"]).lower()}
- external_data_required: {str(decision["external_data_required"]).lower()}
- ready_for_fresh_validation: {str(decision["ready_for_fresh_validation"]).lower()}
- ready_for_submission_without_fresh: {str(decision["ready_for_submission_without_fresh"]).lower()}
- recommended_next: {decision["recommended_next"]}

## Safety

- old directories modified: false
- new experiments run: false
- matcher/evaluator run: false
- candidates/protocols added: false
- final_test used for tuning: false
"""
    write_text(ROOT / "reports/week1_freeze_report.md", md)
    return decision
