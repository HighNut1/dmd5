"""Lock FVC2002_DB1_A as an observed fresh failure."""

from __future__ import annotations

from typing import Any

from . import EXPECTED_SPLIT_HASH, ROOT, WEEK2, WEEK2F, read_json, write_json, write_text


def run() -> dict[str, Any]:
    fresh = read_json(WEEK2 / "results/fresh_validation_decision.json", {})
    protocol = read_json(WEEK2F / "results/protocol_integrity_audit.json", {})
    component = read_json(WEEK2F / "results/component_distribution_audit.json", {})
    threshold = read_json(WEEK2F / "results/threshold_failure_audit.json", {})
    domain = read_json(WEEK2F / "results/exporter_domain_audit.json", {})
    week2f = read_json(WEEK2F / "results/week2f_failure_decision.json", {})
    payload: dict[str, Any] = {
        "dataset": "FVC2002_DB1_A",
        "dataset_path": "data/processed/FVC2002/DB1_A",
        "protocol_id": "P0_local_unused_fresh",
        "split_hash": EXPECTED_SPLIT_HASH,
        "manual_gate_pass": True,
        "protocol_integrity_pass": protocol.get("protocol_integrity_pass") is True,
        "fresh_failure_confirmed": week2f.get("fresh_failure_confirmed") is True,
        "metrics": {
            "G2_fresh_EER": 0.1267842834,
            "KOST_v1_H2_fresh_EER": 0.1267842834,
            "Final_KOST_KG_fresh_EER": fresh.get("final_method_fresh_EER"),
            "FAR": 0.0170072115,
            "FRR": 0.5142857143,
            "balanced": fresh.get("threshold_balanced"),
            "rejected_genuine_pairs_at_T11": "576 / 1120",
        },
        "component": {
            "soft_EER": component.get("final_soft_EER"),
            "ternary_EER": component.get("final_ternary_EER"),
            "fusion_EER": component.get("final_fusion_EER"),
            "active_overlap_issue": component.get("active_overlap_issue") is True,
            "dominant_failure_component": component.get("dominant_failure_component"),
        },
        "failure_attribution": {
            "source_feature_domain_shift": domain.get("fresh_failure_likely_due_to_domain_or_source_feature_generalization") is True,
            "threshold_transfer_failure": threshold.get("threshold_failure_confirmed") is True,
            "preprocessing_issue_likely": domain.get("preprocessing_issue_likely") is True,
            "exporter_issue_for_KOST_path": not bool(domain.get("exporter_valid_for_KOST_path")),
            "protocol_contamination": not bool(protocol.get("protocol_integrity_pass")),
            "likely_primary_cause": week2f.get("likely_primary_cause"),
        },
        "lock_rules": {
            "FVC2002_DB1_A_final_is_now_observed": True,
            "cannot_be_used_as_fresh_validation_again": True,
            "cannot_tune_KOST_candidate_zNorm_T11_using_this_final": True,
            "may_be_used_only_for_diagnostic_failure_analysis": True,
            "future_improved_method_using_DB1_observations_requires_new_held_out_confirm_dataset": True,
        },
    }
    write_json(ROOT / "results/fvc2002_db1_fresh_failure_lock.json", payload)
    md = f"""# FVC2002_DB1_A Fresh Failure Lock

- dataset: FVC2002_DB1_A
- dataset path: data/processed/FVC2002/DB1_A
- protocol id: P0_local_unused_fresh
- split hash: {EXPECTED_SPLIT_HASH}
- fresh failure confirmed: {payload["fresh_failure_confirmed"]}
- protocol integrity pass: {payload["protocol_integrity_pass"]}
- final method fresh EER: {payload["metrics"]["Final_KOST_KG_fresh_EER"]}
- balanced at T11: {payload["metrics"]["balanced"]}
- rejected genuine pairs at T11: 576 / 1120
- likely cause: source-feature/domain shift plus threshold-transfer failure

FVC2002_DB1_A is now an observed diagnostic failure set. It cannot be reused as fresh confirmation evidence, and DB1 final observations cannot be used for post-hoc tuning of KOST, zNorm, T11, or any candidate later claimed as freshly validated.
"""
    write_text(ROOT / "reports/fvc2002_db1_fresh_failure_lock.md", md)
    return payload

