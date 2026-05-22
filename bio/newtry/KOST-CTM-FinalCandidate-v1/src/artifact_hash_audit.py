from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    CANDIDATE,
    CONFIGS_DIR,
    KOST_V1_TEMPLATES,
    NOTICE,
    PAIR_ROOT,
    PHASE2B_TEMPLATES,
    PHASE2C_RESULTS,
    PHASE2D_ROOT,
    PHASE2D_RESULTS,
    RESULTS_DIR,
    SCHEME_ROOT,
    file_record,
    write_json,
)


def _source_files() -> list[Path]:
    return sorted((SCHEME_ROOT / "src").glob("*.py")) + [SCHEME_ROOT / "run_final_candidate_package.py"]


def run(config_path: Path) -> dict[str, Any]:
    paths = {
        "phase2d_config": PHASE2D_ROOT / "configs/kost_phase2d_frozen_h2_znorm_t11.json",
        "phase2d_final_confirm_eval": PHASE2D_RESULTS / "final_confirm_eval.json",
        "phase2d_final_confirm_csv": PHASE2D_RESULTS / "final_confirm_eval.csv",
        "phase2c_h2_znorm_final_score": PHASE2C_RESULTS / f"{CANDIDATE}/scores_final_test_znorm.csv",
        "phase2c_h2_znorm_allpairs_score": PHASE2C_RESULTS / f"{CANDIDATE}/scores_final_allpairs_znorm.csv",
        "cohort_manifest": PHASE2C_RESULTS / "cohort_normalization_manifest.json",
        "threshold_protocol_registry": PHASE2C_RESULTS / "pre_registered_threshold_protocols.json",
        "phase2b_key_gated_manifest": PHASE2B_TEMPLATES / f"{CANDIDATE}/template_manifest.json",
        "kost_v1_h2_template_manifest": KOST_V1_TEMPLATES / "H2_hadamard_q8_m768/template_manifest.json",
        "pairs_calibration": PAIR_ROOT / "pairs_calibration.csv",
        "pairs_validation": PAIR_ROOT / "pairs_validation.csv",
        "pairs_final_test": PAIR_ROOT / "pairs_final_test.csv",
        "final_candidate_config": config_path,
    }
    records = {name: file_record(path, critical=False) for name, path in paths.items()}
    source_records = {str(path.relative_to(SCHEME_ROOT)): file_record(path, critical=True) for path in _source_files() if path.exists()}
    payload = {
        "notice": NOTICE,
        "artifact_hashes": records,
        "phase2d_source_hashes": source_records,
        "read_only_inputs": True,
        "final_test_used_for_new_selection": False,
    }
    write_json(RESULTS_DIR / "final_artifact_hash_audit.json", payload)
    return payload
