"""Week3A final report."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_text


def run(
    audit: dict[str, Any],
    lock: dict[str, Any],
    claims: dict[str, Any],
    readiness: dict[str, Any],
    h1: dict[str, Any],
    reservation: dict[str, Any],
    roadmap: dict[str, Any],
    patch: dict[str, Any],
    risks: dict[str, Any],
    guardrail: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    venue_rows = [
        [
            v["venue"],
            v["readiness_after_fresh_failure"],
            v["blocker"],
            v["required_repair"],
            v["recommended_action"],
        ]
        for v in readiness.get("venues", [])
    ]
    md = f"""# KOST-CTM Week3A Fresh Failure Response Report

## 1. Resource Audit

- Week2 resources: {audit.get("groups", {}).get("Week2FreshValidation", {}).get("found")} / {audit.get("groups", {}).get("Week2FreshValidation", {}).get("total")}
- Week2F resources: {audit.get("groups", {}).get("Week2F", {}).get("found")} / {audit.get("groups", {}).get("Week2F", {}).get("total")}
- Week1 resources: {audit.get("groups", {}).get("Week1Freeze", {}).get("found")} / {audit.get("groups", {}).get("Week1Freeze", {}).get("total")}
- manuscript/final package resources: {audit.get("groups", {}).get("ManuscriptFinalPackage", {}).get("found")} / {audit.get("groups", {}).get("ManuscriptFinalPackage", {}).get("total")}
- missing required: {audit.get("missing_required", [])}

## 2. Fresh Failure Lock

- dataset: {lock.get("dataset")}
- protocol: {lock.get("protocol_id")}
- fresh failure confirmed: {lock.get("fresh_failure_confirmed")}
- final method fresh EER: {lock.get("metrics", {}).get("Final_KOST_KG_fresh_EER")}
- threshold balanced: {lock.get("metrics", {}).get("balanced")}
- likely cause: {lock.get("failure_attribution", {}).get("likely_primary_cause")}
- DB1 future status: diagnostic_observed_not_fresh

## 3. Claim Update

- current-protocol claim: {claims.get("claim_status", {}).get("current_protocol_claim")}
- fresh validation claim: {claims.get("claim_status", {}).get("fresh_validation_claim")}
- forbidden claims: {', '.join(claims.get("forbidden_claims", []))}
- recommended wording: {claims.get("recommended_wording")}

## 4. CCF-B Readiness Reassessment

{markdown_table(["venue", "readiness_after_failure", "blocker", "required_repair", "recommendation"], venue_rows)}

## 5. H1 Baseline Repair Plan

- H1 replay issue: expected/actual EER {h1.get("h1_replay_issue", {}).get("expected_EER")} / {h1.get("h1_replay_issue", {}).get("actual_EER")}
- fresh baseline impact: {h1.get("fresh_baseline_impact")}
- repair steps: {len(h1.get("repair_steps", []))} planned steps

## 6. Next Fresh Dataset Reservation

- reserved dataset: {reservation.get("reserved_dataset")}
- reserved path: {reservation.get("reserved_dataset_path")}
- not evaluated: {reservation.get("not_evaluated")}
- manual gate required: {reservation.get("manual_gate_required_before_run")}
- why selected: {reservation.get("reason")}

## 7. Domain Generalization Roadmap

- recommended priority order: {', '.join(roadmap.get("recommended_priority_order", []))}
- options: {', '.join([o.get("id", "") + ':' + o.get("name", "") for o in roadmap.get("options", [])])}

## 8. Manuscript Patch Plan

- patch plan file: {patch.get("file")}
- abstract/results/limitations/discussion/future-work updates required.

## 9. Risk Register Update

- high-risk items: {len(risks.get("risks", []))}
- examples: first fresh validation failed; fresh EER > 12%; threshold FRR > 50%; no trusted H1 fresh baseline; DB1_A no longer fresh confirm.

## 10. No-tuning Guardrail

- DB1 final cannot be used for tuning: {guardrail.get("rules", {}).get("DB1_final_cannot_be_used_for_tuning")}
- new confirm required: {guardrail.get("rules", {}).get("DB1_diagnostic_use_requires_new_confirm_dataset")}
- threshold/candidate changes prohibited for frozen claim: {guardrail.get("rules", {}).get("any_threshold_change_after_Week2E_invalidates_frozen_fresh_claim")}

## 11. Decision

- ready_for_ccfb_submission_now: {decision.get("ready_for_ccfb_submission_now")}
- recommended next phase: {'; '.join(decision.get("recommended_next_phase", []))}
- paper option recommendation: {decision.get("recommendation")}
"""
    write_text(ROOT / "reports/week3a_fresh_failure_response_report.md", md)
    return {"report": "reports/week3a_fresh_failure_response_report.md"}

