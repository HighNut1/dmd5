"""Fresh validation decision against Week1 frozen success criteria."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, safe_float, write_json


def run(h1_eval: dict[str, Any], final_eval: dict[str, Any], security: dict[str, Any]) -> dict[str, Any]:
    final_eer = safe_float(final_eval.get("fresh_reference_EER"))
    h1_eer = safe_float(h1_eval.get("fresh_reference_EER"))
    h1_available = h1_eval.get("status") not in {"blocked", "unavailable_due_h1_old_protocol_replay_failed"} and h1_eer is not None
    balanced = safe_float(final_eval.get("fresh_balanced_error"))
    allpairs = safe_float(final_eval.get("fresh_allpairs"))
    h1_allpairs = safe_float(h1_eval.get("fresh_allpairs"))
    unknown = security.get("unknown_key", {}).get("unknown_key_pass") is True
    stolen = security.get("stolen_key", {}).get("stolen_sub7") is True
    revocation = security.get("revocation", {}).get("revocation_pass") is True
    leakage = security.get("leakage", {}).get("leakage_improved") is True
    allpairs_ok = allpairs is not None and (allpairs <= 0.09278 or (h1_allpairs is not None and allpairs <= h1_allpairs + 0.01))
    primary = bool(
        final_eer is not None
        and final_eer < 0.070
        and balanced is not None
        and balanced <= 0.08
        and allpairs_ok
        and unknown
        and stolen
        and revocation
        and leakage
    )
    secondary = bool(
        final_eer is not None
        and h1_available
        and final_eer < h1_eer
        and unknown
        and stolen
        and balanced is not None
        and balanced <= 0.12
    )
    failure = bool(
        (final_eer is not None and h1_available and final_eer >= h1_eer)
        or not unknown
        or not revocation
        or not leakage
        or (balanced is not None and balanced > 0.12)
    )
    payload = {
        "primary_success": primary,
        "secondary_success_evaluable": h1_available,
        "secondary_success": secondary,
        "failure": failure,
        "H1_fresh_EER": h1_eer,
        "H1_fresh_baseline_available": h1_available,
        "final_method_fresh_EER": final_eer,
        "threshold_balanced": balanced,
        "g2_oracle_diagnostic_caveat": True,
        "unknown_key_pass": unknown,
        "stolen_key_sub7": stolen,
        "revocation_pass": revocation,
        "leakage_improved": leakage,
        "final_test_used_for_selection": False,
        "no_post_hoc_tuning": True,
        "no_tuning_performed": True,
        "deploy_claim_allowed": False,
        "manuscript_implication": "Fresh validation did not pass the pre-registered success criteria; report this as a failed fresh validation and keep the current-protocol result as diagnostic.",
        "recommended_manuscript_update": "Report fresh validation result exactly, including failures; do not claim deploy-ready.",
    }
    write_json(ROOT / "results/fresh_validation_decision.json", payload)
    return payload
