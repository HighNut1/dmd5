from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

MODE_LINE = (
    "FINGERPRINT-MULTIVIEW-FEATURE-FUSION-V1 MODE: single-modal multi-view feature-level fusion; "
    "global branch plus local patch branch; ArcFace/SupCon/binary losses; CTM guarded; no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
CONFIG_DIR = STAGE_ROOT / "configs"
CHECKPOINTS_DIR = STAGE_ROOT / "checkpoints"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
CACHE_DIR = STAGE_ROOT / "cache"
RESULTS_DIR = STAGE_ROOT / "results"
PLOTS_DIR = STAGE_ROOT / "plots"
REPORTS_DIR = STAGE_ROOT / "reports"

ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
)
BASELINE_DIR = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
)
BASELINE_TRAIN_NPZ = BASELINE_DIR / "train_embeddings.npz"
BASELINE_TEST_NPZ = BASELINE_DIR / "test_embeddings.npz"
DATASET_CANDIDATES = [
    BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004core" / "train",
    BIO_ROOT / "data" / "processed" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004enhance",
    BIO_ROOT / "data" / "processed" / "FVC2004merge" / "train",
]

STAGEA_ROOT = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA"
FINAL_D4_ROOT = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
PER_BIT_TARGET = BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "per_bit_quality_target.csv"
REPR_V1_ROOT = BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1"

REFERENCE_FILES = {
    "aligned_checkpoint": ALIGNED_CHECKPOINT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "final_d4_dir": FINAL_D4_ROOT,
    "final_d4_config": FINAL_D4_ROOT / "final_d4_config.json",
    "final_d4_selected_bits_audit": FINAL_D4_ROOT / "final_d4_selected_bits_audit.csv",
    "representation_v1_decision": REPR_V1_ROOT / "results" / "representation_learning_v1_decision_report.json",
    "representation_v1_summary": REPR_V1_ROOT / "results" / "representation_learning_v1_summary.csv",
    "representation_v1_best": REPR_V1_ROOT / "results" / "best_representation_candidate.json",
    "representation_v1_report": REPR_V1_ROOT / "reports" / "ctm_compatible_representation_learning_v1_report.md",
    "bqct_extended_master": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    "bqct_guardrail": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_guardrail_table.csv",
    "baseline_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    "best_ctm_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    "stageA_summary": STAGEA_ROOT / "results" / "stageA_summary.csv",
    "stageA_full1024": STAGEA_ROOT / "results" / "full1024_eval.csv",
    "stageA_allpairs": STAGEA_ROOT / "results" / "allpairs_tail_eval.csv",
    "stageA_frozen_d4": STAGEA_ROOT / "results" / "frozen_d4_eval.csv",
    "stageA_recomputed_d4": STAGEA_ROOT / "results" / "recomputed_d4_eval.csv",
    "per_bit_quality_target": PER_BIT_TARGET,
}

GUARD = {
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "representation_v1_best_eer": 0.0721264367816092,
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
    "r0_unknown_key_eer": 0.0,
    "r0_revocation": 0.4090270671248436,
    "r0_selected_bit_quality_gap": 0.43661274332468797,
    "r0_weighted_hamming_gap": 0.28913826828261524,
}

PY_COMPILE_FILES = [
    "run_multiview_feature_fusion_v1.py",
    "load_fusion_resources.py",
    "real_image_dataset_builder_fusion.py",
    "multiview_patch_generator.py",
    "global_branch_wrapper.py",
    "local_branch_wrapper.py",
    "fusion_model.py",
    "trainable_scope_fusion.py",
    "identity_balanced_sampler_fusion.py",
    "arcface_loss_fusion.py",
    "supcon_loss_fusion.py",
    "binary_regularization_loss_fusion.py",
    "branch_diversity_loss.py",
    "ctm_compatible_loss_fusion.py",
    "geometry_preserve_loss_fusion.py",
    "fusion_losses.py",
    "ctm_mask_loader_fusion.py",
    "train_multiview_feature_fusion.py",
    "export_fusion_embeddings.py",
    "evaluate_branch_and_fused_spaces.py",
    "evaluate_fusion_checkpoints.py",
    "evaluate_fusion_security.py",
    "recomputed_ctm_probe_fusion.py",
    "select_fusion_candidate.py",
    "plot_multiview_feature_fusion.py",
    "summarize_multiview_feature_fusion.py",
]

SUMMARY_FIELDS = [
    "group_name",
    "epoch",
    "checkpoint_tag",
    "fusion_type",
    "real_image_training",
    "real_dataloader_forward_backward",
    "global_branch_grad_nonzero",
    "local_branch_grad_nonzero",
    "fusion_head_grad_nonzero",
    "export_from_real_checkpoint",
    "global_recomputed_ctm_eer",
    "local_recomputed_ctm_eer",
    "fused_recomputed_ctm_eer",
    "global_frozen_ctm_eer",
    "local_frozen_ctm_eer",
    "fused_frozen_ctm_eer",
    "global_gate_eer",
    "local_gate_eer",
    "fused_gate_eer",
    "global_allpairs_eer",
    "local_allpairs_eer",
    "fused_allpairs_eer",
    "global_overlap",
    "local_overlap",
    "fused_overlap",
    "fused_improves_over_global",
    "local_nontrivial",
    "branch_cosine_mean",
    "branch_cosine_std",
    "fusion_gate_mean",
    "fusion_gate_std",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "bit_entropy_mean",
    "balance_deviation_mean",
    "selected_bit_quality_gap",
    "weighted_hamming_gap",
    "safe_feasible",
    "strict_deploy",
    "progress_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]


def set_seed(seed: int = 20260515) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside multiview fusion v1 stage: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CHECKPOINTS_DIR, EMBEDDINGS_DIR, CACHE_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR):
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


def list_new_files() -> list[str]:
    return [str(path.relative_to(STAGE_ROOT)) for path in sorted(STAGE_ROOT.rglob("*")) if path.is_file()]


def cleanup_pycache() -> None:
    for path in STAGE_ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def resource_audit() -> dict[str, Any]:
    loaded, missing, rows = [], [], []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    dataset_rows = [{"path": str(path), "exists": path.exists()} for path in DATASET_CANDIDATES]
    audit = {
        "stage": "fingerprint_multiview_feature_fusion_v1",
        "mode_line": MODE_LINE,
        "created_at": now_utc_iso(),
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
        "dataset_candidates": dataset_rows,
        "write_root": str(STAGE_ROOT),
        "no_old_directory_writes": True,
        "single_modal_multi_view_feature_fusion": True,
        "not_true_multimodal": True,
        "real_model_initialized_only_from_aligned_checkpoint": True,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def required_resource_missing(audit: dict[str, Any]) -> list[str]:
    required = {"aligned_checkpoint", "baseline_train_embeddings", "baseline_test_embeddings", "per_bit_quality_target"}
    return sorted(required.intersection(set(audit.get("missing_sources", []))))

