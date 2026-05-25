"""Read-only resource audit for Week3A."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import CLAIM_AUDIT, FIGURE_PREP, FINAL, MANUSCRIPT, ROOT, WEEK1, WEEK2, WEEK2F, file_record, write_json


def run() -> dict[str, Any]:
    groups: dict[str, list[tuple[Path, str, bool]]] = {
        "Week2FreshValidation": [
            (WEEK2 / "results/fresh_validation_decision.json", "fresh validation decision", True),
            (WEEK2 / "results/fresh_eval_summary.csv", "fresh eval summary", True),
            (WEEK2 / "results/fresh_security_summary.json", "fresh security json", True),
            (WEEK2 / "results/fresh_security_summary.csv", "fresh security csv", True),
            (WEEK2 / "results/fresh_bootstrap_stability.json", "fresh bootstrap json", True),
            (WEEK2 / "results/fresh_bootstrap_stability.csv", "fresh bootstrap csv", True),
            (WEEK2 / "results/fresh_subgroup_stability.csv", "fresh subgroup csv", True),
            (WEEK2 / "reports/week2_fresh_validation_report.md", "Week2 report", True),
            (WEEK2 / "results/week2d_decision.json", "Week2D decision", True),
            (WEEK2 / "results/method_specific_exporter_gate.json", "method-specific exporter gate", True),
            (WEEK2 / "results/g2_oracle_caveat.json", "G2 oracle caveat", True),
            (WEEK2 / "results/h1_old_protocol_replay_gate.json", "H1 old replay gate", True),
        ],
        "Week2F": [
            (WEEK2F / "results/week2f_failure_decision.json", "Week2F decision", True),
            (WEEK2F / "results/protocol_integrity_audit.json", "protocol integrity", True),
            (WEEK2F / "results/dataset_quality_audit.json", "dataset quality", True),
            (WEEK2F / "results/split_distribution_audit.json", "split distribution", True),
            (WEEK2F / "results/component_distribution_audit.json", "component distribution", True),
            (WEEK2F / "results/score_distribution_audit.json", "score distribution", True),
            (WEEK2F / "results/threshold_failure_audit.json", "threshold failure", True),
            (WEEK2F / "results/exporter_domain_audit.json", "exporter/domain audit", True),
            (WEEK2F / "results/security_failure_audit.json", "security failure", True),
            (WEEK2F / "results/baseline_gap_audit.json", "baseline gap", True),
            (WEEK2F / "reports/week2f_fresh_failure_attribution_report.md", "Week2F report", True),
            (WEEK2F / "reports/manuscript_fresh_failure_update.md", "fresh failure manuscript update", True),
        ],
        "Week1Freeze": [
            (WEEK1 / "results/fresh_data_inventory.csv", "fresh data inventory csv", True),
            (WEEK1 / "results/fresh_data_inventory.json", "fresh data inventory json", True),
            (WEEK1 / "results/fresh_protocol_preregistration.json", "fresh protocol preregistration", True),
            (WEEK1 / "results/fresh_eval_matrix_lock.json", "fresh eval matrix", True),
            (WEEK1 / "results/success_criteria_lock.json", "success criteria", True),
            (WEEK1 / "results/no_tuning_policy.json", "no tuning policy", True),
            (WEEK1 / "reports/risk_register.md", "risk register report", True),
        ],
        "ManuscriptFinalPackage": [
            (MANUSCRIPT / "manuscript/kost_ctm_manuscript_polished.md", "polished manuscript", True),
            (FINAL / "results/final_candidate_metrics.json", "final candidate metrics", True),
            (CLAIM_AUDIT / "results/final_claim_matrix.json", "claim matrix", True),
            (FIGURE_PREP / "reports/figure_citation_prep_report.md", "figure citation prep report", True),
        ],
    }
    out: dict[str, Any] = {"groups": {}, "resources": [], "read_only": True}
    for group, entries in groups.items():
        records = [file_record(path, role, required) for path, role, required in entries]
        out["groups"][group] = {
            "found": sum(1 for r in records if r["found"]),
            "total": len(records),
            "missing_required": [r["path"] for r in records if r["required"] and not r["found"]],
            "resources": records,
        }
        out["resources"].extend(records)
    missing_required = [r["path"] for r in out["resources"] if r["required"] and not r["found"]]
    out["missing_required"] = missing_required
    out["blocking_issue"] = bool(missing_required)
    write_json(ROOT / "results/input_resource_audit.json", out)
    return out

