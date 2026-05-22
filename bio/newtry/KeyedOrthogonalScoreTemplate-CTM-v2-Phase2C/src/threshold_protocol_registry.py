from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import PRIMARY_PROTOCOL, RESULTS_DIR, write_json


def threshold_protocols() -> list[dict[str, Any]]:
    return [
        {"protocol": "T0_dev_eer_threshold", "score_variant": "raw", "family": "baseline", "primary": False},
        {"protocol": "T1_dev_imp_far_0p001", "score_variant": "raw", "family": "impostor_tail", "target_far": 0.001, "primary": False},
        {"protocol": "T2_dev_imp_far_0p002", "score_variant": "raw", "family": "impostor_tail", "target_far": 0.002, "primary": False},
        {"protocol": "T3_dev_imp_far_0p005", "score_variant": "raw", "family": "impostor_tail", "target_far": 0.005, "primary": False},
        {"protocol": "T4_dev_imp_far_0p010", "score_variant": "raw", "family": "impostor_tail", "target_far": 0.010, "primary": True},
        {"protocol": "T5_dev_imp_far_0p020", "score_variant": "raw", "family": "impostor_tail", "target_far": 0.020, "primary": False},
        {"protocol": "T6_dev_imp_far_0p050", "score_variant": "raw", "family": "impostor_tail", "target_far": 0.050, "primary": False},
        {"protocol": "T7_cal_val_min_far_0p010", "score_variant": "raw", "family": "cal_val_stable", "target_far": 0.010, "combine": "min", "primary": False},
        {"protocol": "T8_cal_val_mean_far_0p010", "score_variant": "raw", "family": "cal_val_stable", "target_far": 0.010, "combine": "mean", "primary": False},
        {"protocol": "T9_cal_val_max_far_0p010", "score_variant": "raw", "family": "cal_val_stable", "target_far": 0.010, "combine": "max", "primary": False},
        {"protocol": "T10_dev_hard_impostor_tail", "score_variant": "raw", "family": "hard_tail", "target_far": 0.010, "primary": False},
        {"protocol": "T11_znorm_imp_far_0p010", "score_variant": "z_norm", "family": "cohort_norm", "target_far": 0.010, "primary": False},
        {"protocol": "T12_tnorm_imp_far_0p010", "score_variant": "t_norm", "family": "cohort_norm", "target_far": 0.010, "primary": False},
        {"protocol": "T13_zt_norm_imp_far_0p010", "score_variant": "zt_norm", "family": "cohort_norm", "target_far": 0.010, "primary": False},
        {"protocol": "T14_zt_norm_imp_far_0p020", "score_variant": "zt_norm", "family": "cohort_norm", "target_far": 0.020, "primary": False},
        {"protocol": "T15_quality_norm_imp_far_0p010", "score_variant": "quality_norm", "family": "quality_norm", "target_far": 0.010, "primary": False},
    ]


def write_threshold_protocol_registry() -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).isoformat()
    payload = {
        "scheme": "KOST-CTM-v2-Phase2C",
        "registry_timestamp": timestamp,
        "registry_written_before_eval": True,
        "no_protocols_added_after_eval": True,
        "primary_protocol": PRIMARY_PROTOCOL,
        "num_diagnostic_protocols": len(threshold_protocols()) - 1,
        "final_test_used_for_threshold": False,
        "protocols": threshold_protocols(),
    }
    write_json(RESULTS_DIR / "pre_registered_threshold_protocols.json", payload)
    return payload
