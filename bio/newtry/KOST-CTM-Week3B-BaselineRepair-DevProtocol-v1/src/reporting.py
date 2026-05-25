"""Week3B final report builder."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_text


def run(
    audit: dict[str, Any],
    gap: dict[str, Any],
    preprocess: dict[str, Any],
    repair: dict[str, Any],
    replay: dict[str, Any],
    h1_db1: dict[str, Any],
    alt: dict[str, Any],
    db1: dict[str, Any],
    db2: dict[str, Any],
    dev: dict[str, Any],
    risk: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    md = f"""# KOST-CTM Week3B Baseline Repair and Dev Protocol Report

## 1. Resource Audit

- Week3A resources: {audit.get("groups", {}).get("Week3A", {}).get("found")} / {audit.get("groups", {}).get("Week3A", {}).get("total")}
- Week2 resources: {audit.get("groups", {}).get("Week2", {}).get("found")} / {audit.get("groups", {}).get("Week2", {}).get("total")}
- H1 artifacts: {audit.get("groups", {}).get("H1Artifacts", {}).get("found")} / {audit.get("groups", {}).get("H1Artifacts", {}).get("total")}
- DB1 resources: {audit.get("groups", {}).get("DB1", {}).get("found")} / {audit.get("groups", {}).get("DB1", {}).get("total")}
- DB2 resources: {audit.get("groups", {}).get("DB2", {}).get("found")} / {audit.get("groups", {}).get("DB2", {}).get("total")}
- missing required: {audit.get("missing_required", [])}

## 2. H1 Replay Gap Audit

- likely issue: {', '.join(gap.get("likely_gap_sources", []))}
- high confidence issue found: {gap.get("high_confidence_issue_found")}
- repair feasible: {gap.get("repair_feasible")}
- proposed repair: {gap.get("repair_recommendation")}
- preprocess mismatch found: {preprocess.get("obvious_preprocess_mismatch_found")}

## 3. H1 Repair / Replay

- repair applied: {repair.get("repair_applied")}
- repair type: {repair.get("repair_type")}
- expected EER: {gap.get("expected_EER")}
- actual EER: {gap.get("actual_EER")}
- expected allpairs: {gap.get("expected_allpairs")}
- actual allpairs: {gap.get("actual_allpairs")}
- h1_replay_repaired_pass: {replay.get("h1_replay_repaired_pass")}

## 4. H1 DB1 Diagnostic Baseline

- status: {h1_db1.get("status")}
- reason: {h1_db1.get("reason")}
- h1_db1_diagnostic_available: {h1_db1.get("h1_db1_diagnostic_available")}
- diagnostic caveat: {h1_db1.get("diagnostic_caveat")}

## 5. Alternative Baseline Plan

- needed: {alt.get("needed")}
- recommended alternatives: {', '.join(alt.get("recommended_alternatives", []))}
- limitations: {'; '.join(alt.get("limitations", []))}

## 6. DB1 Diagnostic Protocol

- DB1 status: {db1.get("db1_status")}
- allowed uses: {', '.join(db1.get("allowed_uses", []))}
- forbidden uses: {', '.join(db1.get("forbidden_uses", []))}

## 7. DB2 Confirm Guardrail

- reserved dataset: {db2.get("reserved_dataset")}
- protected from eval: {db2.get("do_not_evaluate_now")}
- manual gate required: {db2.get("manual_gate_required")}
- one-shot confirm required: {db2.get("future_DB2_run_must_be_one_shot_after_method_freeze")}

## 8. Week3C Development Protocol

- development data allowed: {', '.join(dev.get("development_data_allowed", []))}
- DB2 excluded: {dev.get("db2_excluded")}
- candidate themes: {', '.join([k + ':' + v for k, v in dev.get("candidate_development_themes", {}).items()])}
- pre-registration requirements: candidate/version/threshold must be frozen before DB2 confirm

## 9. Risk Update

- H1 baseline gap status: {risk.get("h1_baseline_gap_status")}
- risk count: {len(risk.get("risks", []))}

## 10. Decision

- h1_repair_status: {decision.get("h1_repair_status")}
- h1_db1_diagnostic_available: {decision.get("h1_db1_diagnostic_available")}
- db1_diagnostic_protocol_ready: {decision.get("db1_diagnostic_protocol_ready")}
- db2_confirm_guardrail_ready: {decision.get("db2_confirm_guardrail_ready")}
- week3c_dev_protocol_ready: {decision.get("week3c_dev_protocol_ready")}
- ready_for_week3c: {decision.get("ready_for_week3c")}
- recommended_next: {decision.get("recommended_next")}
"""
    write_text(ROOT / "reports/week3b_baseline_repair_dev_protocol_report.md", md)
    return {"report": "reports/week3b_baseline_repair_dev_protocol_report.md"}

