from __future__ import annotations

from typing import Any

from . import (
    BIO_ROOT,
    KOST_V1_RESULTS,
    NEWTRY_ROOT,
    NOTICE,
    PAIR_ROOT,
    PHASE2B_RESULTS,
    PHASE2C_RESULTS,
    PHASE2D_RESULTS,
    RESULTS_DIR,
    file_record,
    write_json,
)


def run(allow_missing_optional: bool = False) -> dict[str, Any]:
    resources: dict[str, dict[str, Any]] = {}

    required = {
        "phase2d_decision": PHASE2D_RESULTS / "phase2d_decision.json",
        "phase2d_final_confirm_json": PHASE2D_RESULTS / "final_confirm_eval.json",
        "phase2d_final_confirm_csv": PHASE2D_RESULTS / "final_confirm_eval.csv",
        "phase2d_bootstrap": PHASE2D_RESULTS / "bootstrap_stability.json",
        "phase2d_security_json": PHASE2D_RESULTS / "security_confirm_summary.json",
        "phase2d_security_csv": PHASE2D_RESULTS / "security_confirm_summary.csv",
        "phase2d_subgroup": PHASE2D_RESULTS / "subgroup_stability.csv",
        "phase2d_report": BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/reports/kost_phase2d_frozen_confirm_report.md",
        "phase2c_threshold_eval": PHASE2C_RESULTS / "threshold_protocol_eval_summary.csv",
        "phase2c_threshold_registry": PHASE2C_RESULTS / "pre_registered_threshold_protocols.json",
        "phase2c_cohort_manifest": PHASE2C_RESULTS / "cohort_normalization_manifest.json",
        "phase2b_equivalence": PHASE2B_RESULTS / "correct_key_equivalence_summary.csv",
        "phase2b_unknown": PHASE2B_RESULTS / "unknown_key_summary.csv",
        "phase2b_leakage": PHASE2B_RESULTS / "leakage_summary.csv",
        "phase2b_stolen": PHASE2B_RESULTS / "stolen_key_summary.csv",
        "phase2b_revocation": PHASE2B_RESULTS / "revocation_summary.csv",
        "kost_v1_eval": KOST_V1_RESULTS / "kost_eval_summary.csv",
    }
    optional = {
        "phase2c_h2_znorm_final": PHASE2C_RESULTS / "H2_KG_shuffle_q8/scores_final_test_znorm.csv",
        "phase2c_h2_znorm_allpairs": PHASE2C_RESULTS / "H2_KG_shuffle_q8/scores_final_allpairs_znorm.csv",
        "kost_v1_unknown": KOST_V1_RESULTS / "security_unknown_key_summary.csv",
        "kost_v1_stolen": KOST_V1_RESULTS / "security_stolen_key_summary.csv",
        "kost_v1_revocation": KOST_V1_RESULTS / "security_revocation_summary.csv",
        "kost_v1_leakage": KOST_V1_RESULTS / "leakage_summary.csv",
        "qctf_systemb_eval": NEWTRY_ROOT / "OFGG2ProtectedMatcher-SystemB-v1/results/systemb_eval_summary.csv",
        "qctf_systemb_decision": NEWTRY_ROOT / "OFGG2ProtectedMatcher-SystemB-v1/results/systemb_decision.json",
        "ksp_eval": NEWTRY_ROOT / "KeyedScoreProjection-CTM-v1/results/ksp_eval_summary.csv",
        "ksp_decision": NEWTRY_ROOT / "KeyedScoreProjection-CTM-v1/results/ksp_ctm_decision.json",
        "h1_distill_phase1a": NEWTRY_ROOT / "OFGG2FusionThresholdDistill-v2/results/phase1a/reference_final_summary.csv",
        "pairs_calibration": PAIR_ROOT / "pairs_calibration.csv",
        "pairs_validation": PAIR_ROOT / "pairs_validation.csv",
        "pairs_final_test": PAIR_ROOT / "pairs_final_test.csv",
    }

    for name, path in required.items():
        resources[name] = file_record(path, critical=True)
    for name, path in optional.items():
        resources[name] = file_record(path, critical=False)

    missing_required = [name for name, rec in resources.items() if rec["critical"] and not rec["found"]]
    payload = {
        "notice": NOTICE,
        "resources": resources,
        "missing_required": missing_required,
        "missing_optional": [name for name, rec in resources.items() if not rec["critical"] and not rec["found"]],
        "allow_missing_optional": allow_missing_optional,
        "read_only": True,
        "final_test_used_for_new_selection": False,
        "pass": not missing_required and (allow_missing_optional or True),
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", payload)
    if missing_required:
        raise FileNotFoundError(f"Missing required resources: {missing_required}")
    return payload
