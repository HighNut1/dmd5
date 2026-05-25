"""Markdown report for Week2F attribution."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_text


def _get(d: dict[str, Any], path: list[str], default: Any = None) -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return cur if cur is not None else default


def run(
    protocol: dict[str, Any],
    quality: dict[str, Any],
    split: dict[str, Any],
    component: dict[str, Any],
    score: dict[str, Any],
    threshold: dict[str, Any],
    domain: dict[str, Any],
    security: dict[str, Any],
    baseline: dict[str, Any],
    manuscript: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    comp_rows = [
        ["soft", component.get("final_soft_EER")],
        ["ternary", component.get("final_ternary_EER")],
        ["fusion", component.get("final_fusion_EER")],
    ]
    md = f"""# Week2F Fresh Failure Attribution Report

## A. Protocol Integrity

- protocol_integrity_pass: {protocol.get("protocol_integrity_pass")}
- manual_gate_pass: {protocol.get("manual_gate_pass")}
- split_hash_unchanged: {protocol.get("split_hash_unchanged")}
- final_not_used_for_threshold: {protocol.get("final_not_used_for_threshold")}
- no_post_hoc_tuning: {protocol.get("no_post_hoc_tuning")}
- H1 unavailable caveat present: {protocol.get("h1_unavailable_caveat_present")}
- G2 diagnostic caveat present: {protocol.get("g2_oracle_caveat_present")}

## B. Fresh Dataset Quality

- image count: {quality.get("image_count")}
- corrupted images: {quality.get("corrupted_images")}
- quality shift: {quality.get("quality_shift")}
- active count final-dev mean gap: {quality.get("active_count_final_minus_dev_mean")}
- active count shift: {quality.get("active_count_shift")}
- image size distribution: {quality.get("image_size_distribution")}

## C. Split Distribution

- final harder than dev: {split.get("final_harder_than_dev")}
- final impostor more dangerous than dev: {split.get("final_impostor_more_dangerous_than_dev")}
- final genuine p50 minus dev p50: {split.get("final_genuine_p50_minus_dev_p50")}
- final impostor p50 minus dev p50: {split.get("final_impostor_p50_minus_dev_p50")}
- pair construction issues: {split.get("pair_construction_issues")}

## D. Component Failure

{markdown_table(["component", "final EER"], comp_rows)}

- active overlap issue: {component.get("active_overlap_issue")}
- dominant failure component: {component.get("dominant_failure_component")}
- G2 fresh score matches KOST v1: {component.get("g2_fresh_score_matches_kost_v1")}

## E. Score Distribution

- fresh final method EER: {score.get("fresh_final_method_EER")}
- current-protocol reference EER: {score.get("current_protocol_reference_EER")}
- fresh minus current EER: {score.get("fresh_minus_current_EER")}
- fresh allpairs: {score.get("fresh_allpairs")}
- current-protocol allpairs: {score.get("current_protocol_allpairs")}
- score shift: {score.get("score_shift_vs_current_protocol")}
- hardest genuine pairs: {score.get("top_hardest_genuine_pairs_file")}
- dangerous impostor pairs: {score.get("top_dangerous_impostor_pairs_file")}

## F. Threshold Failure

- fresh T11 threshold: {threshold.get("fresh_T11_threshold")}
- final FAR: {threshold.get("fresh_final_FAR")}
- final FRR: {threshold.get("fresh_final_FRR")}
- balanced: {threshold.get("fresh_balanced_error")}
- final EER threshold diagnostic only: {threshold.get("final_optimal_threshold_diagnostic_only")}
- threshold gap: {threshold.get("threshold_gap_T11_minus_final_EER_threshold")}
- final genuine accepted / rejected: {threshold.get("final_genuine_accepted_count_score_ge_threshold")} / {threshold.get("final_genuine_rejected_count_score_lt_threshold")}
- final impostor false accepts: {threshold.get("final_impostor_false_accept_count_score_ge_threshold")}
- reason: {threshold.get("why_FRR_is_high")}

## G. Exporter / Domain Attribution

- exporter valid for KOST path: {domain.get("exporter_valid_for_KOST_path")}
- preprocessing issue likely: {domain.get("preprocessing_issue_likely")}
- domain/source-feature generalization likely: {domain.get("fresh_failure_likely_due_to_domain_or_source_feature_generalization")}
- evidence: {'; '.join(domain.get("evidence", []))}

## H. Security Failure

- unknown-key: {_get(security, ["unknown_key", "pass"])}
- stolen-key EER: {_get(security, ["stolen_key", "stolen_key_EER"])}
- stolen sub7: {_get(security, ["stolen_key", "stolen_sub7"])}
- revocation classification: {_get(security, ["revocation", "classification"])}
- leakage classification: {_get(security, ["leakage", "classification"])}
- security failure type: {security.get("security_failure_type")}

## I. Baseline Gap

- H1 fresh baseline available: {baseline.get("H1_fresh_baseline_available")}
- H1 old protocol replay pass: {baseline.get("H1_old_protocol_replay_pass")}
- secondary success vs H1 evaluable: {baseline.get("secondary_success_vs_H1_evaluable")}
- impact: {baseline.get("impact")}
- recommended H1 next step: {baseline.get("recommended_H1_baseline_next_step")}

## J. Manuscript Implication

- update file: {manuscript.get("manuscript_update_file")}
- current-protocol result remains a current-protocol diagnostic result.
- fresh validation claim must say the pre-registered FVC2002_DB1_A run failed.
- no cross-dataset validation success or deployment claim is supported.

## K. Decision

- fresh_failure_confirmed: {decision.get("fresh_failure_confirmed")}
- likely_primary_cause: {decision.get("likely_primary_cause")}
- threshold_failure_confirmed: {decision.get("threshold_failure_confirmed")}
- can_submit_CCFB_now: {decision.get("can_submit_CCFB_now")}
- recommended_next: {decision.get("recommended_next")}
"""
    write_text(ROOT / "reports/week2f_fresh_failure_attribution_report.md", md)
    return {"report": "reports/week2f_fresh_failure_attribution_report.md"}

