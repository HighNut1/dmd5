from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, CACHE_DIR, CONFIGS_DIR, RESULTS_DIR, SCHEME_ROOT, write_json
from .determinism_utils import file_hash_record, runtime_environment


CONFIRM_DIR = RESULTS_DIR / "phase1a_confirm_a1"
H1_CHECKPOINT = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/checkpoints/H1_datahub_score_soft_step6.pth"
H1_TRAIN_NPZ = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz"
H1_TEST_NPZ = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/test_embeddings.npz"
PHASE1A_A1_EVAL = RESULTS_DIR / "phase1a/A1_l4h_s4_lr5e8_k128_h01_p8_eval"
CONFIRM_CONFIG = CONFIGS_DIR / "threshold_distill_v2_phase1a_confirm_a1.json"
NOBIN_CONFIG = BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json"

PHASE1A_A1_REFERENCE = {
    "Final-D4 EER": 0.0723760263,
    "full1024": 0.0779967159,
    "allpairs": 0.0918103448,
    "unknown": 0.0,
    "revocation": 0.4094730178,
    "deploy": True,
    "selected_bit_flip_vs_H1": 0.0001193576,
}


def _read_eval_row(eval_rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    for row in eval_rows:
        if str(row.get("candidate")) == str(name):
            return row
    return {}


def _read_seed_values(path: Path) -> np.ndarray:
    values: list[float] = []
    if not path.exists():
        return np.asarray([], dtype=np.float64)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            values.append(float(row["ctm_weighted_eer"]))
    return np.asarray(values, dtype=np.float64)


def _selected_profile_paths() -> dict[str, Path]:
    paths: dict[str, Path] = {"no_binarization_config": NOBIN_CONFIG}
    if NOBIN_CONFIG.exists():
        config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
        for key in ("final_d4_config", "profile_cache"):
            if key in config:
                paths[key] = Path(str(config[key]))
    return paths


def write_resource_hash_audit(*, registry: dict[str, Any], deterministic_reports: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    confirm_scripts = [
        "phase1a_confirm_a1_registry.py",
        "phase1a_confirm_a1_runner.py",
        "determinism_utils.py",
        "confirm_reproducibility_audit.py",
        "confirm_stability_repeats.py",
        "confirm_decision.py",
        "fresh_protocol_feasibility_audit.py",
        "paired_delta_analysis.py",
        "error_pair_transition.py",
        "score_distribution_audit.py",
        "reporting.py",
    ]
    pair_paths = {
        "pairs_calibration": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_calibration.csv",
        "pairs_validation": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_validation.csv",
        "pairs_final_test": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_final_test.csv",
    }
    teacher_paths = {
        "teacher_scores_calibration": CACHE_DIR / "teacher_scores_calibration.csv",
        "teacher_scores_validation": CACHE_DIR / "teacher_scores_validation.csv",
        "teacher_scores_final_test": CACHE_DIR / "teacher_scores_final_test.csv",
        "teacher_scores_final_allpairs": CACHE_DIR / "teacher_scores_final_allpairs.csv",
    }
    payload = {
        "h1_checkpoint": file_hash_record(H1_CHECKPOINT),
        "h1_train_embeddings": file_hash_record(H1_TRAIN_NPZ),
        "h1_test_embeddings": file_hash_record(H1_TEST_NPZ),
        "teacher_score_cache": {key: file_hash_record(path) for key, path in teacher_paths.items()},
        "hard_pairs_k128": file_hash_record(RESULTS_DIR / "phase0b/hard_pairs_k128.csv"),
        "pair_tables": {key: file_hash_record(path) for key, path in pair_paths.items()},
        "selected_dims_profile": {key: file_hash_record(path) for key, path in _selected_profile_paths().items()},
        "config_json": file_hash_record(CONFIRM_CONFIG),
        "registry": {
            "registry_timestamp": registry.get("registry_timestamp"),
            "training_start_timestamp": registry.get("training_start_timestamp"),
            "registry_written_before_training": registry.get("registry_written_before_training"),
            "no_training_time_candidates_added": registry.get("no_training_time_candidates_added"),
        },
        "code_files": {name: file_hash_record(SCHEME_ROOT / "src" / name) for name in confirm_scripts if (SCHEME_ROOT / "src" / name).exists()},
        "run_script": file_hash_record(SCHEME_ROOT / "run_ofg_g2_fusion_threshold_distill_v2.py"),
        "runtime_environment": runtime_environment(),
        "deterministic_reports": deterministic_reports or [],
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "random_seeds_used": registry.get("repeat_seeds", []),
        "nondeterminism_risks": [
            "CUDA kernels may still have nondeterministic implementations despite deterministic flags.",
            "Phase1A original A1 was produced before this explicit resource hash audit, so exact mismatch requires seed-row/config/hash diagnosis.",
        ],
        "final_test_used_for_training": False,
    }
    write_json(CONFIRM_DIR / "resource_hash_audit.json", payload)
    return payload


def run_reproducibility_audit(eval_rows: list[dict[str, Any]], *, primary_name: str = "A1_confirm_seed20260521") -> dict[str, Any]:
    row = _read_eval_row(eval_rows, primary_name)
    phase1a_seed = _read_seed_values(PHASE1A_A1_EVAL / "d4_seed_rows.csv")
    confirm_seed = _read_seed_values(CONFIRM_DIR / f"{primary_name}_eval/d4_seed_rows.csv")
    n = min(int(phase1a_seed.size), int(confirm_seed.size))
    seed_row_max_abs_diff = float(np.max(np.abs(confirm_seed[:n] - phase1a_seed[:n]))) if n else None
    diffs = {
        "final_d4_diff": abs(float(row.get("Final-D4 EER", 1.0)) - PHASE1A_A1_REFERENCE["Final-D4 EER"]) if row else None,
        "full1024_diff": abs(float(row.get("full1024", 1.0)) - PHASE1A_A1_REFERENCE["full1024"]) if row else None,
        "allpairs_diff": abs(float(row.get("allpairs", 1.0)) - PHASE1A_A1_REFERENCE["allpairs"]) if row else None,
        "selected_flip_diff": abs(float(row.get("selected_bit_flip_vs_H1", 1.0)) - PHASE1A_A1_REFERENCE["selected_bit_flip_vs_H1"]) if row else None,
        "seed_row_max_abs_diff": seed_row_max_abs_diff,
    }
    exact = bool(
        row
        and diffs["final_d4_diff"] is not None
        and diffs["final_d4_diff"] <= 1e-6
        and diffs["full1024_diff"] <= 1e-6
        and diffs["allpairs_diff"] <= 1e-6
        and bool(row.get("deploy"))
        and not bool(row.get("final_test_used_for_training", False))
    )
    diagnosis = {
        "dataloader_order_possible": bool(not exact),
        "cudnn_nondeterminism_possible": bool(not exact),
        "hard_pair_manifest_hash_recorded": True,
        "config_hash_recorded": True,
        "evaluator_seed_rows_match": bool(seed_row_max_abs_diff is not None and seed_row_max_abs_diff <= 1e-12),
        "notes": [] if exact else ["Exact numeric replay did not match Phase1A A1 tolerance; inspect resource_hash_audit and seed-row diffs."],
    }
    payload = {
        "primary_repeat": primary_name,
        "expected": PHASE1A_A1_REFERENCE,
        "actual": row,
        "diffs": diffs,
        "exact_reproducibility_pass": exact,
        "diagnosis": diagnosis,
        "final_test_used_for_training": False,
    }
    write_json(CONFIRM_DIR / "reproducibility_audit.json", payload)
    return payload
