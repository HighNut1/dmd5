"""Week3 no-tuning guardrail."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run() -> dict[str, Any]:
    rules = {
        "DB1_final_cannot_be_used_for_tuning": True,
        "DB1_diagnostic_use_requires_new_confirm_dataset": True,
        "any_new_method_after_Week2E_must_be_separately_versioned": True,
        "any_threshold_change_after_Week2E_invalidates_frozen_fresh_claim": True,
        "next_fresh_dataset_must_be_reserved_before_evaluation": True,
        "failures_must_remain_in_paper_audit_trail": True,
        "DB1_derived_changes_must_be_labeled_development_or_diagnostic": True,
        "no_fresh_final_feedback_loop": True,
        "no_deploy_ready_claim": True,
    }
    payload = {"rules": rules, "policy_written": True}
    write_json(ROOT / "results/week3_no_tuning_guardrail.json", payload)
    md = "# Week3 No-Tuning Guardrail\n\n" + "\n".join(f"- {k}: {v}" for k, v in rules.items()) + "\n"
    write_text(ROOT / "reports/week3_no_tuning_guardrail.md", md)
    return payload

