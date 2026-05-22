from __future__ import annotations

from typing import Any

from . import ALPHA_SOFT, ALPHA_TERNARY, RESULTS_DIR, SELECTED_G, TAU_TERNARY, write_json


def ksp_candidates() -> list[dict[str, Any]]:
    base = {
        "alpha_soft": ALPHA_SOFT,
        "alpha_ternary": ALPHA_TERNARY,
        "tau": TAU_TERNARY,
        "selected_dims": "Final-D4/G768",
        "quant_scale_source": "calibration_validation_only",
        "cohort_source": "calibration_validation_train_only",
        "final_test_used_for_selection": False,
    }
    rows = [
        {"candidate": "O0_G2_oracle_reference", "M": 0, "q_bits": None, "cohort_norm": False, "protected_oracle": "oracle", "deploy_ready": False, "leakage_preflag": "oracle_only_not_protected"},
        {"candidate": "F1_float_countsketch_m768", "M": 768, "q_bits": None, "cohort_norm": False, "protected_oracle": "float_diagnostic", "deploy_ready": False, "leakage_preflag": "leakage_warning_float_sketch"},
        {"candidate": "F2_float_countsketch_m512", "M": 512, "q_bits": None, "cohort_norm": False, "protected_oracle": "float_diagnostic", "deploy_ready": False, "leakage_preflag": "leakage_warning_float_sketch"},
        {"candidate": "Q1_q8_countsketch_m768", "M": 768, "q_bits": 8, "cohort_norm": False, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "leakage_warning_high_M_q8"},
        {"candidate": "Q2_q8_countsketch_m512", "M": 512, "q_bits": 8, "cohort_norm": False, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "moderate_leakage_warning"},
        {"candidate": "Q3_q8_countsketch_m384", "M": 384, "q_bits": 8, "cohort_norm": False, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "moderate_leakage_warning"},
        {"candidate": "Q4_q6_countsketch_m512", "M": 512, "q_bits": 6, "cohort_norm": False, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "moderate_leakage_warning"},
        {"candidate": "Q5_q8_m512_cohort_norm", "M": 512, "q_bits": 8, "cohort_norm": True, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "moderate_leakage_warning"},
        {"candidate": "Q6_q6_m512_cohort_norm", "M": 512, "q_bits": 6, "cohort_norm": True, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "moderate_leakage_warning"},
        {"candidate": "Q7_q8_m384_cohort_norm", "M": 384, "q_bits": 8, "cohort_norm": True, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "moderate_leakage_warning"},
        {"candidate": "Q8_q4_m512_cohort_norm", "M": 512, "q_bits": 4, "cohort_norm": True, "protected_oracle": "protected", "deploy_ready": False, "leakage_preflag": "lower_precision_leakage_warning"},
    ]
    return [{**base, **row} for row in rows]


def candidate_by_name(name: str) -> dict[str, Any]:
    for row in ksp_candidates():
        if row["candidate"] == name:
            return row
    raise KeyError(name)


def storage_bits(candidate: dict[str, Any]) -> int:
    if candidate["candidate"] == "O0_G2_oracle_reference":
        return 0
    m = int(candidate["M"])
    q = candidate.get("q_bits")
    if q is None:
        return 3 * m * 32
    return 3 * m * int(q)


def write_sketch_spec() -> dict[str, Any]:
    variants = []
    for row in ksp_candidates():
        variants.append({**row, "storage_bits": storage_bits(row), "raw_z_stored": False, "per_dim_confidence_stored": False})
    payload = {
        "scheme": "KSP-CTM v1",
        "exploratory_notice": "KSP-CTM v1 is exploratory because previous final-reference results have already been observed. Any formal deploy claim requires a later frozen single-candidate confirmatory protocol or fresh held-out data.",
        "math": {
            "soft": "CountSketch of u=tanh(10*z) over Final-D4 selected dims",
            "ternary": "CountSketch of sign(z)*I(abs(z)>=0.02)",
            "active": "CountSketch of I(abs(z)>=0.02)",
            "score": "0.05*soft_dist_est + 0.95*ternary_dist_est",
        },
        "variants": variants,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "sketch_spec.json", payload)
    return payload

