from __future__ import annotations

from typing import Any

from . import CANDIDATE, PAIR_ROOT, PHASE2B_RESULTS, PHASE2B_TEMPLATES, PHASE2C_RESULTS, RESULTS_DIR, KOST_V1_RESULTS, file_record, write_json


def run_resource_audit() -> dict[str, Any]:
    paths = {
        "phase2c_decision": PHASE2C_RESULTS / "phase2c_decision.json",
        "phase2c_threshold_summary": PHASE2C_RESULTS / "threshold_protocol_eval_summary.csv",
        "phase2c_security_recheck": PHASE2C_RESULTS / "security_recheck_summary.csv",
        "phase2c_cohort_manifest": PHASE2C_RESULTS / "cohort_normalization_manifest.json",
        "phase2c_h2_threshold_eval": PHASE2C_RESULTS / CANDIDATE / "threshold_protocol_eval.csv",
        "phase2b_h2_scores_final": PHASE2B_RESULTS / CANDIDATE / "scores_final_test.csv",
        "phase2b_unknown": PHASE2B_RESULTS / "unknown_key_summary.csv",
        "phase2b_stolen": PHASE2B_RESULTS / "stolen_key_summary.csv",
        "phase2b_revocation": PHASE2B_RESULTS / "revocation_summary.csv",
        "phase2b_leakage": PHASE2B_RESULTS / "leakage_summary.csv",
        "phase2b_h2_template_manifest": PHASE2B_TEMPLATES / CANDIDATE / "template_manifest.json",
        "pairs_calibration": PAIR_ROOT / "pairs_calibration.csv",
        "pairs_validation": PAIR_ROOT / "pairs_validation.csv",
        "pairs_final_test": PAIR_ROOT / "pairs_final_test.csv",
        "kost_v1_eval_summary": KOST_V1_RESULTS / "kost_eval_summary.csv",
    }
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        paths[f"phase2c_h2_znorm_{split}"] = PHASE2C_RESULTS / CANDIDATE / f"scores_{split}_znorm.csv"
        paths[f"phase2b_h2_raw_{split}"] = PHASE2B_RESULTS / CANDIDATE / f"scores_{split}.csv"
    records = {name: file_record(path) for name, path in paths.items()}
    missing = [name for name, rec in records.items() if rec["critical"] and not rec["found"]]
    payload = {
        "scheme": "KOST-CTM-v2-Phase2D",
        "records": records,
        "all_critical_found": not missing,
        "missing_critical": missing,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", payload)
    return payload
