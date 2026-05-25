"""Freeze success and failure criteria for future fresh validation."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, now_iso, write_json, write_text


def run() -> dict[str, Any]:
    primary = {
        "fresh_reference_EER_lt": 0.070,
        "fresh_allpairs_condition": "fresh_allpairs <= 0.09278 or not worse than H1 fresh baseline by more than predeclared tolerance",
        "unknown_key_pass": True,
        "stolen_key_sub7": True,
        "revocation_pass": True,
        "leakage_improved": True,
        "threshold_balanced_lte": 0.08,
        "final_test_used_for_selection": False,
    }
    secondary = {
        "fresh_reference_EER_lt_H1_fresh_EER": True,
        "security_guardrails_pass": True,
        "threshold_does_not_catastrophically_fail": True,
        "allpairs_not_worse_than_H1_by_large_margin": True,
    }
    failure = [
        "fresh EER not better than H1",
        "unknown/revocation/leakage key guardrail fails",
        "threshold transfer collapses",
        "success requires post-hoc threshold/candidate adjustment",
        "fresh final used to tune anything",
    ]
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": "pre_eval_freeze",
        "success_criteria_frozen": True,
        "primary_success": primary,
        "secondary_success": secondary,
        "failure": failure,
        "claim_limits": {
            "no_deploy_claim_from_current_protocol_alone": True,
            "fresh_validation_still_required_for_formal_deploy_claim": True,
        },
    }
    payload["generated_at"] = now_iso()
    write_json(ROOT / "results/success_criteria_lock.json", payload)
    md = f"""# Success Criteria

These criteria are frozen before any future fresh validation.

## Primary Success

{markdown_table(["Criterion", "Frozen value"], primary.items())}

## Secondary Success

{markdown_table(["Criterion", "Frozen value"], secondary.items())}

## Failure Criteria

{chr(10).join(f"- {item}" for item in failure)}

## Claim Limits

- No deploy claim from current protocol alone.
- Formal deploy claim requires fresh validation.
"""
    write_text(ROOT / "reports/success_criteria.md", md)
    return payload
