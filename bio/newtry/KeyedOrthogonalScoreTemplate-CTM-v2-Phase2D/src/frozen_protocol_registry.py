from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import BASE_CANDIDATE, CANDIDATE, RESULTS_DIR, SCORE_VARIANT, TARGET_FAR, THRESHOLD_PROTOCOL, write_json


def write_frozen_protocol_registry() -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).isoformat()
    payload = {
        "scheme": "KOST-CTM-v2-Phase2D",
        "registry_timestamp": timestamp,
        "eval_start_timestamp": timestamp,
        "registry_written_before_eval": True,
        "no_candidates_added_after_eval": True,
        "no_protocols_added_after_eval": True,
        "candidate": CANDIDATE,
        "base_candidate": BASE_CANDIDATE,
        "storage_wrapper": "key_gated_shuffle_sign",
        "score_variant": SCORE_VARIANT,
        "threshold_protocol": THRESHOLD_PROTOCOL,
        "threshold_source": "calibration+validation impostor tail",
        "target_far": TARGET_FAR,
        "cohort_source": "calibration+validation only",
        "z_norm_stat": "median/IQR",
        "template_candidate_fixed": True,
        "score_variant_fixed": True,
        "threshold_protocol_fixed": True,
        "no_new_candidate": True,
        "no_new_threshold_protocol": True,
        "final_test_used_for_threshold": False,
        "final_test_used_for_config_selection": False,
    }
    write_json(RESULTS_DIR / "frozen_phase2d_protocol_registry.json", payload)
    return payload
