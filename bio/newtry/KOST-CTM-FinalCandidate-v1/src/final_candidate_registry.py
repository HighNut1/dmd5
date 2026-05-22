from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import BASE_CANDIDATE, CANDIDATE, METHOD_NAME, NOTICE, RESULTS_DIR, SCORE_VARIANT, THRESHOLD, THRESHOLD_PROTOCOL, write_json


def run() -> dict[str, Any]:
    payload = {
        "notice": NOTICE,
        "method_name": METHOD_NAME,
        "base": BASE_CANDIDATE,
        "candidate": CANDIDATE,
        "storage_wrapper": "key_gated_shuffle_sign",
        "score_variant": SCORE_VARIANT,
        "threshold_protocol": THRESHOLD_PROTOCOL,
        "target_far": 0.010,
        "threshold": THRESHOLD,
        "cohort_source": "calibration+validation only",
        "candidate_frozen_after": "Phase2C diagnostic success",
        "confirmed_in": "Phase2D",
        "no_new_candidate": True,
        "no_new_threshold_protocol": True,
        "formal_deploy_claim_allowed": False,
        "fresh_protocol_available": False,
        "registry_timestamp": datetime.now(timezone.utc).isoformat(),
        "final_test_used_for_new_selection": False,
    }
    write_json(RESULTS_DIR / "final_candidate_registry.json", payload)
    return payload
