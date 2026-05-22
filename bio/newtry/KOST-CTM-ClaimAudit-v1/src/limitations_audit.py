from __future__ import annotations

from typing import Any

from . import FINAL_PAPER, RESULTS_DIR, write_json


def run() -> dict[str, Any]:
    path = FINAL_PAPER / "limitations.md"
    text = path.read_text(encoding="utf-8", errors="replace").lower() if path.exists() else ""
    checks = {
        "no_fresh_held_out_protocol_available": "no unused fresh held-out protocol" in text or "no fresh held-out protocol" in text,
        "formal_deploy_claim_not_allowed": "formal deploy claim is not allowed" in text,
        "final_reference_already_observed": "final-reference set has already been observed" in text,
        "with_key_invertibility_risk_remains": "with-key invertibility risk remains" in text,
        "strict_reject_depends_on_key_tag_validation": "strict reject" in text or "key/tag validation" in text or "key checks" in text,
        "subgroup_instability_warning": "subgroup" in text and "warning" in text,
        "current_protocol_frozen_diagnostic_success": "current-protocol frozen diagnostic" in text,
        "fresh_external_validation_required": "fresh" in text and "validation" in text,
    }
    payload = {
        "checks": checks,
        "missing": [key for key, ok in checks.items() if not ok],
        "pass": all(checks.values()),
    }
    write_json(RESULTS_DIR / "limitations_audit.json", payload)
    return payload
