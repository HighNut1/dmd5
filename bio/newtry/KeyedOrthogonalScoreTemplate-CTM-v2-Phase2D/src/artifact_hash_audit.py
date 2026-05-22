from __future__ import annotations

from pathlib import Path
from typing import Any

from . import CANDIDATE, CONFIGS_DIR, PAIR_ROOT, PHASE2B_RESULTS, PHASE2B_TEMPLATES, PHASE2C_RESULTS, RESULTS_DIR, SCHEME_ROOT, file_record, write_json


def run_artifact_hash_audit(config_path: Path) -> dict[str, Any]:
    records: dict[str, Any] = {
        "phase2c_threshold_protocol_eval_summary": file_record(PHASE2C_RESULTS / "threshold_protocol_eval_summary.csv"),
        "phase2c_h2_znorm_calibration": file_record(PHASE2C_RESULTS / CANDIDATE / "scores_calibration_znorm.csv"),
        "phase2c_h2_znorm_validation": file_record(PHASE2C_RESULTS / CANDIDATE / "scores_validation_znorm.csv"),
        "phase2c_h2_znorm_final_test": file_record(PHASE2C_RESULTS / CANDIDATE / "scores_final_test_znorm.csv"),
        "phase2c_h2_znorm_final_allpairs": file_record(PHASE2C_RESULTS / CANDIDATE / "scores_final_allpairs_znorm.csv"),
        "phase2c_cohort_manifest": file_record(PHASE2C_RESULTS / "cohort_normalization_manifest.json"),
        "phase2b_h2_template_manifest": file_record(PHASE2B_TEMPLATES / CANDIDATE / "template_manifest.json"),
        "phase2b_h2_scores_calibration": file_record(PHASE2B_RESULTS / CANDIDATE / "scores_calibration.csv"),
        "phase2b_h2_scores_validation": file_record(PHASE2B_RESULTS / CANDIDATE / "scores_validation.csv"),
        "phase2b_h2_scores_final_test": file_record(PHASE2B_RESULTS / CANDIDATE / "scores_final_test.csv"),
        "phase2b_h2_scores_final_allpairs": file_record(PHASE2B_RESULTS / CANDIDATE / "scores_final_allpairs.csv"),
        "pairs_calibration": file_record(PAIR_ROOT / "pairs_calibration.csv"),
        "pairs_validation": file_record(PAIR_ROOT / "pairs_validation.csv"),
        "pairs_final_test": file_record(PAIR_ROOT / "pairs_final_test.csv"),
        "config": file_record(config_path),
    }
    for path in sorted((SCHEME_ROOT / "src").glob("*.py")):
        records[f"source_{path.name}"] = file_record(path)
    records["source_run_kost_phase2d.py"] = file_record(SCHEME_ROOT / "run_kost_phase2d.py")
    payload = {
        "scheme": "KOST-CTM-v2-Phase2D",
        "records": records,
        "final_test_used_for_selection": False,
        "purpose": "prove frozen confirmation artifacts/code hashes without rewriting prior phases",
    }
    write_json(RESULTS_DIR / "artifact_hash_audit.json", payload)
    return payload
