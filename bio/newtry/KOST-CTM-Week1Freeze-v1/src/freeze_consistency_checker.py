"""Consistency checks for the Week1 freeze outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, CANONICAL, LOCK_RULES, ROOT, has_uncaveated_forbidden_claim, read_json, write_json


def _metric_checks(final_metrics: dict[str, Any], lock: dict[str, Any]) -> list[dict[str, Any]]:
    observed = {
        "reference_EER": final_metrics.get("performance", {}).get("reference_eer"),
        "allpairs": final_metrics.get("performance", {}).get("allpairs"),
        "final_FAR": final_metrics.get("performance", {}).get("final_far_at_frozen_threshold"),
        "final_FRR": final_metrics.get("performance", {}).get("final_frr_at_frozen_threshold"),
        "balanced": final_metrics.get("performance", {}).get("balanced_error"),
        "threshold": final_metrics.get("threshold", {}).get("threshold"),
        "target_far": final_metrics.get("threshold", {}).get("target_dev_far"),
        "no_key_NN_top1": final_metrics.get("security", {}).get("no_key_nn_top1"),
    }
    checks = []
    for key, canonical in CANONICAL.items():
        value = observed.get(key)
        checks.append(
            {
                "metric": key,
                "canonical": canonical,
                "final_candidate_value": value,
                "lock_value": lock.get("method", {}).get("target_far")
                if key == "target_far"
                else (
                    lock.get("method", {}).get("threshold")
                    if key == "threshold"
                    else lock.get("canonical_current_protocol_metrics", {}).get(key)
                ),
                "pass": value is not None and abs(float(value) - float(canonical)) <= 1e-6,
            }
        )
    return checks


def _generated_text() -> str:
    parts = []
    for path in sorted((ROOT / "reports").glob("*.md")) + sorted((ROOT / "results").glob("*.json")):
        try:
            parts.append(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    return "\n".join(parts)


def run(
    resource_audit: dict[str, Any],
    method_lock: dict[str, Any],
    fresh_protocol: dict[str, Any],
    eval_matrix: dict[str, Any],
    success_criteria: dict[str, Any],
    no_tuning_policy: dict[str, Any],
    data_inventory: dict[str, Any],
) -> dict[str, Any]:
    final_metrics = read_json(BIO_ROOT / "newtry/KOST-CTM-FinalCandidate-v1/results/final_candidate_metrics.json", {})
    metric_checks = _metric_checks(final_metrics, method_lock)
    text = _generated_text()
    forbidden_hits = has_uncaveated_forbidden_claim(text)
    lock_rules = method_lock.get("lock_rules", {})
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "metrics_consistent": all(c["pass"] for c in metric_checks),
        "metric_checks": metric_checks,
        "no_missing_required_artifacts": not resource_audit.get("required_missing"),
        "required_missing": resource_audit.get("required_missing", []),
        "no_deploy_ready_overclaim": "deploy-ready" not in forbidden_hits,
        "forbidden_claim_hits": forbidden_hits,
        "fresh_validation_required_caveat_present": bool(
            method_lock.get("claim_status", {}).get("fresh_validation_required")
            and fresh_protocol.get("preregistered_before_eval")
        ),
        "no_candidate_or_protocol_additions": bool(
            lock_rules.get("no_new_candidate")
            and lock_rules.get("no_new_score_variant")
            and lock_rules.get("no_new_threshold_protocol")
        ),
        "no_threshold_or_cohort_change": bool(
            lock_rules.get("no_threshold_change")
            and lock_rules.get("no_z_norm_change")
            and lock_rules.get("no_cohort_change")
        ),
        "success_criteria_frozen": bool(success_criteria.get("success_criteria_frozen")),
        "eval_matrix_frozen": bool(eval_matrix.get("fresh_eval_matrix_frozen")),
        "protocol_registry_written_before_future_eval": bool(fresh_protocol.get("preregistered_before_eval")),
        "data_inventory_did_not_run_matching_eval": bool(
            data_inventory.get("matching_or_eval_run") is False
            and data_inventory.get("fresh_eer_computed") is False
            and data_inventory.get("kost_scores_computed") is False
        ),
        "no_tuning_policy_written": bool(no_tuning_policy.get("policy_written")),
        "fresh_protocol_available": bool(fresh_protocol.get("fresh_protocol_available")),
        "external_data_required": bool(fresh_protocol.get("external_data_required")),
    }
    payload["freeze_complete"] = all(
        [
            payload["metrics_consistent"],
            payload["no_missing_required_artifacts"],
            payload["no_deploy_ready_overclaim"],
            payload["fresh_validation_required_caveat_present"],
            payload["no_candidate_or_protocol_additions"],
            payload["no_threshold_or_cohort_change"],
            payload["success_criteria_frozen"],
            payload["eval_matrix_frozen"],
            payload["protocol_registry_written_before_future_eval"],
            payload["data_inventory_did_not_run_matching_eval"],
            payload["no_tuning_policy_written"],
        ]
    )
    payload["ready_for_fresh_validation"] = bool(
        payload["freeze_complete"] and payload["fresh_protocol_available"]
    )
    write_json(ROOT / "results/freeze_consistency_check.json", payload)
    return payload
