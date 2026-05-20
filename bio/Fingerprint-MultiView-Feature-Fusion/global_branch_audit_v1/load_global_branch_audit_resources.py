from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

MODE_LINE = (
    "GLOBAL-BRANCH-CANDIDATE-AUDIT-V1 MODE: read-only audit for "
    "F4_Gated_Fusion_Light_CTM/epoch3 global branch; recheck CTM/security/stability/guardrails; "
    "no training; no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
RESULTS_DIR = STAGE_ROOT / "results"
REPORTS_DIR = STAGE_ROOT / "reports"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
CACHE_DIR = STAGE_ROOT / "cache"

FUSION_V1_ROOT = BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "v1"
TARGET_GROUP = "F4_Gated_Fusion_Light_CTM"
TARGET_CHECKPOINT = "epoch3"
TARGET_EMBED_DIR = FUSION_V1_ROOT / "embeddings" / f"{TARGET_GROUP}_{TARGET_CHECKPOINT}"
TARGET_TRAIN_EMBEDDINGS = TARGET_EMBED_DIR / "train_embeddings.npz"
TARGET_TEST_EMBEDDINGS = TARGET_EMBED_DIR / "test_embeddings.npz"
TARGET_CHECKPOINT_PATH = FUSION_V1_ROOT / "checkpoints" / f"{TARGET_GROUP}_{TARGET_CHECKPOINT}.pth"

SUMMARY_CSV = FUSION_V1_ROOT / "results" / "multiview_feature_fusion_summary.csv"
FUSION_DECISION_JSON = FUSION_V1_ROOT / "results" / "multiview_feature_fusion_decision_report.json"
FUSION_BEST_JSON = FUSION_V1_ROOT / "results" / "best_fusion_candidate.json"
FUSION_REPORT_MD = FUSION_V1_ROOT / "reports" / "multiview_feature_fusion_v1_report.md"

BASELINE_DIR = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
)
BASELINE_TRAIN_NPZ = BASELINE_DIR / "train_embeddings.npz"
BASELINE_TEST_NPZ = BASELINE_DIR / "test_embeddings.npz"
FINAL_D4_ROOT = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
STAGEA_ROOT = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA"

REFERENCE_FILES = {
    "fusion_v1_summary": SUMMARY_CSV,
    "fusion_v1_decision": FUSION_DECISION_JSON,
    "fusion_v1_best_candidate": FUSION_BEST_JSON,
    "fusion_v1_report": FUSION_REPORT_MD,
    "target_train_embeddings_exact": TARGET_TRAIN_EMBEDDINGS,
    "target_test_embeddings_exact": TARGET_TEST_EMBEDDINGS,
    "target_checkpoint": TARGET_CHECKPOINT_PATH,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "final_d4_dir": FINAL_D4_ROOT,
    "final_d4_config": FINAL_D4_ROOT / "final_d4_config.json",
    "final_d4_selected_bits_audit": FINAL_D4_ROOT / "final_d4_selected_bits_audit.csv",
    "representation_v1_decision": BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "representation_learning_v1_decision_report.json",
    "representation_v1_best": BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "best_representation_candidate.json",
    "representation_v1_summary": BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "representation_learning_v1_summary.csv",
    "bqct_extended_master": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    "bqct_guardrail": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_guardrail_table.csv",
    "baseline_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    "best_ctm_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    "stageA_full1024": STAGEA_ROOT / "results" / "full1024_eval.csv",
    "stageA_allpairs": STAGEA_ROOT / "results" / "allpairs_tail_eval.csv",
    "stageA_frozen_d4": STAGEA_ROOT / "results" / "frozen_d4_eval.csv",
    "stageA_recomputed_d4": STAGEA_ROOT / "results" / "recomputed_d4_eval.csv",
}

GUARD = {
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "representation_v1_best_eer": 0.0721264367816092,
    "fusion_summary_global_eer": 0.07198275862068965,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
}

PY_COMPILE_FILES = [
    "run_global_branch_audit_v1.py",
    "load_global_branch_audit_resources.py",
    "find_target_global_embeddings.py",
    "extract_global_branch_embeddings.py",
    "evaluate_global_branch_raw_geometry.py",
    "evaluate_global_branch_ctm.py",
    "evaluate_global_branch_security.py",
    "evaluate_global_branch_stability.py",
    "compare_global_vs_fused.py",
    "select_global_branch_candidate.py",
    "summarize_global_branch_audit.py",
]


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside global branch audit v1 stage: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, REPORTS_DIR, EMBEDDINGS_DIR, CACHE_DIR):
        ensure_dir(path)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=True) + "\n", encoding="utf-8")


def write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True, allow_nan=True)
    return value


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fieldnames})


def ffloat(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def read_summary_target_row() -> dict[str, Any]:
    if not SUMMARY_CSV.exists():
        return {}
    with SUMMARY_CSV.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("group_name") == TARGET_GROUP and row.get("checkpoint_tag") == TARGET_CHECKPOINT:
                return row
    return {}


def resource_audit() -> dict[str, Any]:
    loaded, missing, rows = [], [], []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    audit = {
        "mode_line": MODE_LINE,
        "stage": "global_branch_candidate_audit_v1",
        "created_at": now_utc_iso(),
        "write_root": str(STAGE_ROOT),
        "read_only_audit": True,
        "no_training": True,
        "no_old_directory_writes": True,
        "target_group": TARGET_GROUP,
        "target_checkpoint": TARGET_CHECKPOINT,
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def list_new_files() -> list[str]:
    return [str(path.relative_to(STAGE_ROOT)) for path in sorted(STAGE_ROOT.rglob("*")) if path.is_file()]


def cleanup_pycache() -> None:
    for path in STAGE_ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)

