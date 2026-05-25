"""Final Week2F failure-attribution decision."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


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
) -> dict[str, Any]:
    threshold_fail = threshold.get("threshold_failure_confirmed") is True
    domain_fail = domain.get("fresh_failure_likely_due_to_domain_or_source_feature_generalization") is True
    exporter_issue = domain.get("preprocessing_issue_likely") is True or domain.get("exporter_valid_for_KOST_path") is False
    if exporter_issue:
        cause = "preprocessing_or_exporter_issue"
    elif domain_fail and threshold_fail:
        cause = "mixed"
    elif domain_fail:
        cause = "source_feature_domain_shift"
    elif threshold_fail:
        cause = "threshold_transfer_failure"
    else:
        cause = "inconclusive"
    if cause in {"source_feature_domain_shift", "threshold_transfer_failure", "mixed"}:
        recommended = (
            "Do not tune the current final candidate. Build a Week3 diagnostic plan, then decide whether to collect more fresh "
            "datasets or develop a new pre-registered domain-robust protocol."
        )
    elif cause == "preprocessing_or_exporter_issue":
        recommended = "Fix exporter/preprocessing evidence first, then rerun from the frozen split with the correction documented."
    else:
        recommended = "Collect additional diagnostics before method changes; keep the fresh failure visible."
    payload: dict[str, Any] = {
        "fresh_failure_confirmed": True,
        "protocol_integrity_pass": protocol.get("protocol_integrity_pass") is True,
        "likely_primary_cause": cause,
        "threshold_failure_confirmed": threshold_fail,
        "security_failure_type": security.get("security_failure_type"),
        "H1_baseline_gap": baseline.get("H1_fresh_baseline_available") is False,
        "recommended_next": recommended,
        "can_submit_CCFB_now": False,
        "what_to_do_before_CCFB": [
            "Either obtain a passing fresh validation under a new pre-registered protocol, or reframe as a diagnostic/failure-analysis paper.",
            "Repair or replace the trusted H1 fresh baseline for fair comparison.",
            "Add real citations and update the manuscript to disclose the failed FVC2002_DB1_A fresh validation.",
        ],
        "diagnostic_not_tuning": True,
        "deploy_claim_allowed": False,
    }
    write_json(ROOT / "results/week2f_failure_decision.json", payload)
    return payload

