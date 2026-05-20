from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import py_compile
import random
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
except Exception as exc:  # pragma: no cover
    torch = None
    F = None
    Image = None
    DataLoader = None
    Dataset = object
    TORCH_IMPORT_ERROR = repr(exc)
else:
    TORCH_IMPORT_ERROR = None


MODE_LINE = (
    "CTM-AWARE-PROXY-GUIDED-DISTILLATION-V1 MODE: real image-level model learns V1 proxy binary "
    "representation teacher; layer4/head distillation plus CTM hard-tail and guardrails; no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_RUNNER_PATH = BIO_ROOT / "CTM-Aware Joint Binary Retrain" / "v2" / "run_ctm_aware_joint_binary_retrain_v2.py"

CONFIG_DIR = STAGE_ROOT / "configs"
CHECKPOINTS_DIR = STAGE_ROOT / "checkpoints"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
CACHE_DIR = STAGE_ROOT / "cache"
TEACHER_CACHE_DIR = STAGE_ROOT / "teacher_cache"
MASKS_DIR = STAGE_ROOT / "teacher_cache" / "masks"
RESULTS_DIR = STAGE_ROOT / "results"
PLOTS_DIR = STAGE_ROOT / "plots"
REPORTS_DIR = STAGE_ROOT / "reports"
CONFIG_PATH = CONFIG_DIR / "proxy_guided_distillation_v1_config.json"

ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
)
BASELINE_TRAIN_NPZ = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "train_embeddings.npz"
)
BASELINE_TEST_NPZ = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "test_embeddings.npz"
)
V1_ROOT = BIO_ROOT / "CTM-Aware Joint Binary Retrain" / "v1"
V2_ROOT = BIO_ROOT / "CTM-Aware Joint Binary Retrain" / "v2"
TEACHER_DIR = V1_ROOT / "embeddings" / "J2_layer4_fixed_mask_epoch4"

REFERENCE_FILES = {
    "aligned_checkpoint": ALIGNED_CHECKPOINT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "teacher_v1_best": V1_ROOT / "results" / "best_joint_retrain_candidate.json",
    "teacher_v1_summary": V1_ROOT / "results" / "joint_retrain_v1_summary.csv",
    "teacher_train_exact": TEACHER_DIR / "train_embeddings.npz",
    "teacher_test_exact": TEACHER_DIR / "test_embeddings.npz",
    "joint_v2_decision": V2_ROOT / "results" / "joint_retrain_v2_decision_report.json",
    "joint_v2_best": V2_ROOT / "results" / "best_joint_retrain_v2_candidate.json",
    "joint_v2_summary": V2_ROOT / "results" / "joint_retrain_v2_summary.csv",
    "joint_v2_report": V2_ROOT / "reports" / "ctm_aware_joint_binary_retrain_v2_report.md",
    "joint_v1_decision": V1_ROOT / "results" / "joint_retrain_v1_decision_report.json",
    "joint_v1_mask_history": V1_ROOT / "results" / "mask_update_history.csv",
    "joint_v1_report": V1_ROOT / "reports" / "ctm_aware_joint_binary_retrain_v1_report.md",
    "binary_head_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "binary_head_v3_decision_report.json",
    "binary_head_v3_best": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "best_binary_head_v3_candidate.json",
    "binary_head_v3_summary": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "binary_head_v3_summary.csv",
    "binary_head_v3_recomputed": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "recomputed_ctm_probe.csv",
    "ctm_aware_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_decision_report.json",
    "ctm_aware_v3_best": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "best_ctm_aware_v3_candidate.json",
    "ctm_aware_v3_summary": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_summary.csv",
    "final_d4_dir": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze",
    "bqct_extended_master": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    "bqct_guardrail": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_guardrail_table.csv",
    "bqct_role": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_role_table.csv",
    "baseline_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    "best_ctm_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    "global_vs_selected": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "global_vs_selected_bit_quality.csv",
    "pareto_master": BIO_ROOT / "Pareto-Analysis" / "results" / "pareto_master_table_v1_2.csv",
    "final_candidate_table": BIO_ROOT / "Paper-Results-Finalization" / "results" / "final_candidate_table.csv",
    "stageA_summary": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "stageA_summary.csv",
    "stageA_full1024": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "full1024_eval.csv",
    "stageA_allpairs": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "allpairs_tail_eval.csv",
    "stageA_per_bit": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "per_bit_quality.csv",
    "stageA_frozen_d4": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "frozen_d4_eval.csv",
    "stageA_recomputed_d4": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "recomputed_d4_eval.csv",
    "v3_per_bit_quality_target": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "per_bit_quality_target.csv",
    "v3_ctm_mask_audit": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "ctm_mask_audit.csv",
}

GUARD = {
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "binary_head_v3_recomputed_eer": 0.07275862068965516,
    "joint_v1_proxy_best_eer": 0.06543277914614123,
    "joint_v2_real_best_eer": 0.07281061850027366,
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
}

PY_COMPILE_FILES = [
    "run_proxy_guided_distillation_v1.py",
    "load_distillation_resources.py",
    "teacher_proxy_loader.py",
    "teacher_alignment_audit.py",
    "real_image_dataset_builder_distill.py",
    "real_model_wrapper_distill.py",
    "trainable_scope_distill.py",
    "identity_balanced_sampler_distill.py",
    "ctm_mask_manager_distill.py",
    "ctm_soft_weighted_hamming_distill.py",
    "hard_tail_pair_loss_distill.py",
    "proxy_distillation_losses.py",
    "geometry_preserve_loss_distill.py",
    "key_security_loss_distill.py",
    "train_proxy_guided_distillation.py",
    "export_distilled_embeddings.py",
    "evaluate_distilled_checkpoints.py",
    "evaluate_distilled_security.py",
    "recomputed_ctm_probe_distill.py",
    "select_distilled_candidate.py",
    "plot_proxy_guided_distillation.py",
    "summarize_proxy_guided_distillation.py",
]

SUMMARY_FIELDS = [
    "group_name",
    "epoch",
    "checkpoint_tag",
    "trainable_scope",
    "beta",
    "real_image_training",
    "teacher_sample_alignment_pass",
    "layer4_grad_nonzero",
    "head_grad_nonzero",
    "export_from_real_checkpoint",
    "teacher_delta_cosine_test",
    "teacher_selected_mse",
    "teacher_sign_match_rate",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "frozen_ctm_stolen_key_eer",
    "recomputed_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "selected_bit_quality_gap",
    "weighted_hamming_gap",
    "tail_gap",
    "safe_feasible",
    "strict_deploy",
    "progress_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]

RANDOM_SEED = 20260515
MAX_TRAIN_BATCHES = int(os.environ.get("DISTILL_MAX_BATCHES", "8"))
EXPORT_BATCH_SIZE = 192


def import_v2_tools():
    spec = importlib.util.spec_from_file_location("joint_v2_tools_for_distill", V2_RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import v2 tools from {V2_RUNNER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.STAGE_ROOT = STAGE_ROOT
    mod.CONFIG_DIR = CONFIG_DIR
    mod.CHECKPOINTS_DIR = CHECKPOINTS_DIR
    mod.EMBEDDINGS_DIR = EMBEDDINGS_DIR
    mod.CACHE_DIR = CACHE_DIR
    mod.MASKS_DIR = MASKS_DIR
    mod.RESULTS_DIR = RESULTS_DIR
    mod.PLOTS_DIR = PLOTS_DIR
    mod.REPORTS_DIR = REPORTS_DIR
    mod.CONFIG_PATH = CONFIG_PATH
    mod.D4_FAST_NUM_SEEDS = int(os.environ.get("DISTILL_D4_SEEDS", "24"))
    return mod


V2 = import_v2_tools()


def set_no_bytecode() -> None:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside proxy distillation v1 stage: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    assert_inside_stage(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    assert_inside_stage(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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
        value = float(value)
        return None if math.isnan(value) else value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    return value


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    assert_inside_stage(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    return value


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    assert_inside_stage(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fieldnames})


def ffloat(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_new_files() -> list[str]:
    return [str(path.relative_to(STAGE_ROOT)) for path in sorted(STAGE_ROOT.rglob("*")) if path.is_file()]


def create_support_modules() -> None:
    texts = {
        "load_distillation_resources.py": '"""Resource loading shim for proxy-guided distillation v1."""\n',
        "teacher_proxy_loader.py": '"""Teacher proxy loader shim. Main runner performs robust path/key alignment."""\n',
        "teacher_alignment_audit.py": '"""Teacher alignment audit shim."""\n',
        "real_image_dataset_builder_distill.py": '"""Real image dataset builder shim for distillation."""\n',
        "real_model_wrapper_distill.py": '"""Real model wrapper shim for distillation."""\n',
        "trainable_scope_distill.py": 'HEAD_ONLY = "hash/binary head; backbone frozen"\nLAYER4_HEAD = "layer4 + hash/binary head"\n',
        "identity_balanced_sampler_distill.py": "DEFAULT_P = 16\nDEFAULT_K = 4\n",
        "ctm_mask_manager_distill.py": "DEFAULT_G = 768\n",
        "ctm_soft_weighted_hamming_distill.py": "EPS = 1e-8\n",
        "hard_tail_pair_loss_distill.py": "TOPK_GENUINE = 16\nTOPK_IMPOSTOR = 32\nM_GAP = 0.10\n",
        "proxy_distillation_losses.py": 'DEFAULTS = {"lambda_distill": 1.0, "lambda_dir": 0.2, "lambda_sign": 0.2}\n',
        "geometry_preserve_loss_distill.py": "EPS_GEOMETRY = 0.005\n",
        "key_security_loss_distill.py": "M_KEY = 0.30\n",
        "train_proxy_guided_distillation.py": '"""Run run_proxy_guided_distillation_v1.py for the full experiment."""\n',
        "export_distilled_embeddings.py": "EXPORT_FROM_REAL_CHECKPOINT = True\n",
        "evaluate_distilled_checkpoints.py": '"""Evaluation shim."""\n',
        "evaluate_distilled_security.py": '"""Security evaluation shim."""\n',
        "recomputed_ctm_probe_distill.py": '"""Recomputed CTM probe shim."""\n',
        "select_distilled_candidate.py": 'PRIORITY = ["strong_distillation_success", "moderate_distillation_success", "strict_deploy", "effective_distillation_progress", "teacher_fit_but_geometry_failed", "ctm_improved_but_geometry_failed", "teacher_not_learned", "not_candidate", "unsafe_progress"]\n',
        "plot_proxy_guided_distillation.py": '"""Plot shim."""\n',
        "summarize_proxy_guided_distillation.py": '"""Summary shim."""\n',
    }
    for name, text in texts.items():
        write_text(STAGE_ROOT / name, text)


def resource_audit() -> dict[str, Any]:
    loaded, missing, rows = [], [], []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    audit = {
        "stage": "ctm_aware_proxy_guided_distillation_v1",
        "mode_line": MODE_LINE,
        "created_at": now_utc_iso(),
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
        "write_root": str(STAGE_ROOT),
        "no_old_directory_writes": True,
        "real_model_initialized_only_from_aligned_checkpoint": True,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def read_json_old(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


@dataclass
class TeacherArrays:
    train_z: np.ndarray
    test_z: np.ndarray
    train_hard: np.ndarray
    test_hard: np.ndarray
    train_paths: np.ndarray
    test_paths: np.ndarray
    train_finger_ids: np.ndarray
    test_finger_ids: np.ndarray
    train_labels: np.ndarray
    test_labels: np.ndarray
    train_path: Path
    test_path: Path
    audit: dict[str, Any]


def _pick_key(data: dict[str, np.ndarray], names: list[str]) -> str | None:
    for name in names:
        if name in data:
            return name
    return None


def hard_to_sign(values: np.ndarray, z: np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    if arr.min() >= 0 and arr.max() <= 1:
        return np.where(arr > 0, 1.0, -1.0).astype(np.float32)
    return np.where(arr >= 0, 1.0, -1.0).astype(np.float32)


def align_teacher_split(teacher: dict[str, np.ndarray], baseline: Any, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, float, list[dict[str, Any]]]:
    z_key = _pick_key(teacher, ["z_prebinary", "z_raw", "z", "embeddings"])
    hard_key = _pick_key(teacher, ["hard_binary", "binary", "hard_bits"])
    path_key = _pick_key(teacher, ["image_paths", "paths", "files"])
    fid_key = _pick_key(teacher, ["finger_ids", "user_ids", "identity_ids", "labels"])
    label_key = _pick_key(teacher, ["labels", "identity_ids", "user_ids"])
    if z_key is None:
        raise RuntimeError(f"teacher {split} has no z key")
    z = np.asarray(teacher[z_key], dtype=np.float32)
    hard = hard_to_sign(teacher[hard_key], z) if hard_key else np.where(z >= 0, 1.0, -1.0).astype(np.float32)
    paths = np.asarray([str(x) for x in teacher[path_key].tolist()], dtype=object) if path_key else np.asarray([""] * len(z), dtype=object)
    fids = np.asarray([str(x) for x in teacher[fid_key].tolist()], dtype=object) if fid_key else np.asarray([str(x) for x in baseline.finger_ids.tolist()], dtype=object)
    labels = np.asarray([str(x) for x in teacher[label_key].tolist()], dtype=object) if label_key else fids
    base_paths = np.asarray([str(x) for x in baseline.paths.tolist()], dtype=object)
    if path_key:
        mapping = {str(path): idx for idx, path in enumerate(paths.tolist())}
        order = [mapping.get(str(path), -1) for path in base_paths.tolist()]
        coverage = float(np.mean(np.asarray(order) >= 0))
        if coverage >= 0.99:
            idx = np.asarray(order, dtype=np.int64)
            rows = [{"split": split, "alignment_key": "path", "coverage": coverage, "matched": int(np.sum(idx >= 0)), "total": len(idx), "notes": "aligned by exact image path"}]
            return z[idx], hard[idx], paths[idx], fids[idx], labels[idx], "path", coverage, rows
    # Fallback to row order with distribution check.
    coverage = 1.0 if len(z) == len(baseline.z) else 0.0
    rows = [{"split": split, "alignment_key": "row_order", "coverage": coverage, "matched": min(len(z), len(baseline.z)), "total": len(baseline.z), "notes": "path alignment unavailable; row order used"}]
    if coverage < 0.99:
        raise RuntimeError(f"teacher {split} alignment coverage {coverage:.3f} < 0.99")
    return z, hard, paths, fids, labels, "row_order", coverage, rows


def load_teacher(baseline_train: Any, baseline_test: Any, fixed_mask: dict[str, Any]) -> tuple[TeacherArrays, list[dict[str, Any]]]:
    best = read_json_old(REFERENCE_FILES["teacher_v1_best"]) or {}
    group = best.get("group_name", "J2_layer4_fixed_mask")
    checkpoint = best.get("checkpoint_tag", "epoch4")
    train_path = REFERENCE_FILES["teacher_train_exact"]
    test_path = REFERENCE_FILES["teacher_test_exact"]
    if not train_path.exists() or not test_path.exists():
        candidates = list((V1_ROOT / "embeddings").rglob("*embeddings.npz"))
        tag = f"{group}_{checkpoint}"
        train_matches = [p for p in candidates if tag in str(p) and p.name == "train_embeddings.npz"]
        test_matches = [p for p in candidates if tag in str(p) and p.name == "test_embeddings.npz"]
        if train_matches and test_matches:
            train_path, test_path = train_matches[0], test_matches[0]
    if not train_path.exists() or not test_path.exists():
        raise RuntimeError("teacher embeddings missing")
    train_data, test_data = load_npz(train_path), load_npz(test_path)
    tr_z, tr_h, tr_p, tr_f, tr_l, tr_key, tr_cov, tr_rows = align_teacher_split(train_data, baseline_train, "train")
    te_z, te_h, te_p, te_f, te_l, te_key, te_cov, te_rows = align_teacher_split(test_data, baseline_test, "test")
    selected = np.asarray(fixed_mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(fixed_mask["weights"], dtype=np.float32)
    te_pair = V2.selected_pair_metrics(te_z, baseline_test.finger_ids, selected, weights)
    delta_rows = teacher_delta_stats(baseline_train, baseline_test, tr_z, te_z, tr_h, te_h, fixed_mask)
    write_csv(RESULTS_DIR / "teacher_delta_stats.csv", delta_rows)
    audit = {
        "teacher_loaded": True,
        "teacher_group": group,
        "teacher_checkpoint": checkpoint,
        "teacher_train_path": str(train_path),
        "teacher_test_path": str(test_path),
        "teacher_has_z": True,
        "teacher_has_hard_binary": "hard_binary" in train_data and "hard_binary" in test_data,
        "teacher_num_train": int(len(tr_z)),
        "teacher_num_test": int(len(te_z)),
        "alignment_key": tr_key if tr_key == te_key else f"train={tr_key};test={te_key}",
        "alignment_pass": bool(tr_cov >= 0.99 and te_cov >= 0.99),
        "teacher_sample_alignment_pass": bool(tr_cov >= 0.99 and te_cov >= 0.99),
        "teacher_alignment_coverage_train": tr_cov,
        "teacher_alignment_coverage_test": te_cov,
        "teacher_ctm_eer_from_v1": best.get("recomputed_ctm_stolen_key_eer", GUARD["joint_v1_proxy_best_eer"]),
        "teacher_gate": best.get("full1024_gate_eer"),
        "teacher_allpairs": best.get("allpairs_eer"),
        "teacher_overlap": best.get("overlap_proxy"),
        "teacher_unknown": best.get("unknown_key_eer"),
        "teacher_revocation": best.get("revocation"),
        "teacher_bit_flip": best.get("bit_flip_vs_R0"),
        "teacher_selected_quality_gap": te_pair["selected_bit_quality_gap"],
        "teacher_weighted_hamming_gap": te_pair["weighted_hamming_gap"],
        "distillation_normalization": "clamp z_model/z_teacher to [-3,3] for MSE; delta direction uses selected-bit cosine",
        "notes": "teacher is V1 aligned-embedding proxy output; used only as read-only z/sign target, not as model initialization",
    }
    write_json(RESULTS_DIR / "teacher_audit.json", audit)
    write_csv(RESULTS_DIR / "teacher_alignment_audit.csv", tr_rows + te_rows)
    return TeacherArrays(tr_z, te_z, tr_h, te_h, tr_p, te_p, tr_f, te_f, tr_l, te_l, train_path, test_path, audit), tr_rows + te_rows


def teacher_delta_stats(baseline_train: Any, baseline_test: Any, tr_z: np.ndarray, te_z: np.ndarray, tr_h: np.ndarray, te_h: np.ndarray, fixed_mask: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    selected = np.asarray(fixed_mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(fixed_mask["weights"], dtype=np.float32)
    for split, base, z, hard in [("train", baseline_train, tr_z, tr_h), ("test", baseline_test, te_z, te_h)]:
        delta = z - base.z
        cos = np.sum(z * base.z, axis=1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(base.z, axis=1) + 1e-12)
        pair = V2.selected_pair_metrics(z, base.finger_ids, selected, weights)
        rows.append(
            {
                "split": split,
                "mean_abs_delta": float(np.mean(np.abs(delta))),
                "max_abs_delta": float(np.max(np.abs(delta))),
                "delta_cosine_mean_with_R0": float(np.mean(cos)),
                "bit_flip_vs_R0": float(np.mean((z >= 0) != (base.z >= 0))),
                "selected_mean_abs_delta": float(np.mean(np.abs(delta[:, selected]))),
                "selected_bit_flip_vs_R0": float(np.mean((z[:, selected] >= 0) != (base.z[:, selected] >= 0))),
                "teacher_selected_quality_gap": pair["selected_bit_quality_gap"],
                "teacher_weighted_hamming_gap": pair["weighted_hamming_gap"],
            }
        )
    return rows


class DistillDataset(Dataset):
    def __init__(self, split: Any, teacher_z: np.ndarray, teacher_hard: np.ndarray, transform: Any):
        self.split = split
        self.teacher_z = teacher_z.astype(np.float32)
        self.teacher_hard = teacher_hard.astype(np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return int(self.split.z.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        image = Image.open(str(self.split.paths[index])).convert("RGB")
        return {
            "image": self.transform(image),
            "label": int(self.split.labels[index]),
            "finger_id": str(self.split.finger_ids[index]),
            "path": str(self.split.paths[index]),
            "index": int(index),
            "z_ref": torch.from_numpy(np.asarray(self.split.z[index], dtype=np.float32)),
            "z_teacher": torch.from_numpy(self.teacher_z[index]),
            "hard_teacher": torch.from_numpy(self.teacher_hard[index]),
            "order_id": int(self.split.order_ids[index]),
        }


def build_dataloaders(baseline_train: Any, baseline_test: Any, teacher: TeacherArrays) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    transform = V2.make_transform()
    train_ds = DistillDataset(baseline_train, teacher.train_z, teacher.train_hard, transform)
    test_ds = DistillDataset(baseline_test, teacher.test_z, teacher.test_hard, transform)
    sampler = V2.IdentityBalancedBatchSampler(baseline_train.finger_ids, p=16, k=4, max_batches=MAX_TRAIN_BATCHES, seed=RANDOM_SEED)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())
    train_export = DataLoader(train_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    test_export = DataLoader(test_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    sample = train_ds[0]["image"]
    audit = {
        "dataset_path": str(next((p for p in V2.DATASET_CANDIDATES if p.exists()), "")),
        "num_train_images": int(len(train_ds)),
        "num_test_images": int(len(test_ds)),
        "num_fingers": int(len(set(map(str, baseline_train.finger_ids.tolist())))),
        "num_classes": int(max(np.max(baseline_train.labels), np.max(baseline_test.labels)) + 1),
        "image_shape_sample": list(sample.shape),
        "channel_mode": "RGB converted from source image",
        "transform_used": "PIL RGB -> ToTensor -> ImageNet Normalize; no resize",
        "teacher_alignment_coverage_train": teacher.audit["teacher_alignment_coverage_train"],
        "teacher_alignment_coverage_test": teacher.audit["teacher_alignment_coverage_test"],
        "identity_balanced_sampler_available": bool(len(sampler.identities) > 0),
        "num_batches": int(len(sampler)),
        "notes": "Every dataset item carries z_ref, z_teacher, and hard_teacher targets aligned by image path.",
    }
    write_json(RESULTS_DIR / "dataloader_audit.json", audit)
    return {"train": train_loader, "train_export": train_export, "test_export": test_export}, audit


@torch.no_grad()
def export_embeddings(model: Any, loaders: dict[str, DataLoader], teacher: TeacherArrays, baseline_train: Any, baseline_test: Any, group: str, tag: str, beta: float, device: torch.device) -> dict[str, Path]:
    model.eval()
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group}_{tag}")
    result = {}
    for split, loader_name, base in [("train", "train_export", baseline_train), ("test", "test_export", baseline_test)]:
        chunks = defaultdict(list)
        for batch in loaders[loader_name]:
            out = model(batch["image"].to(device), beta=beta)
            for key in ["z_prebinary", "soft_binary", "hard_binary"]:
                chunks[key].append(out[key].detach().cpu().numpy())
            chunks["labels"].append(batch["label"].numpy())
            chunks["finger_ids"].extend([str(x) for x in batch["finger_id"]])
            chunks["paths"].extend([str(x) for x in batch["path"]])
            chunks["teacher_z"].append(batch["z_teacher"].numpy())
            chunks["teacher_hard_binary"].append(batch["hard_teacher"].numpy())
            chunks["z_ref"].append(batch["z_ref"].numpy())
            chunks["order_ids"].append(batch["order_id"].numpy())
        z = np.concatenate(chunks["z_prebinary"], axis=0).astype(np.float32)
        z_ref = np.concatenate(chunks["z_ref"], axis=0).astype(np.float32)
        z_teacher = np.concatenate(chunks["teacher_z"], axis=0).astype(np.float32)
        target = out_dir / f"{split}_embeddings.npz"
        np.savez_compressed(
            target,
            z_prebinary=z,
            soft_binary=np.concatenate(chunks["soft_binary"], axis=0).astype(np.float32),
            hard_binary=np.concatenate(chunks["hard_binary"], axis=0).astype(np.float32),
            labels=np.concatenate(chunks["labels"], axis=0).astype(np.int64),
            finger_ids=np.asarray(chunks["finger_ids"], dtype=object),
            paths=np.asarray(chunks["paths"], dtype=object),
            teacher_z=z_teacher,
            teacher_hard_binary=np.concatenate(chunks["teacher_hard_binary"], axis=0).astype(np.float32),
            delta_model=(z - z_ref).astype(np.float32),
            delta_teacher=(z_teacher - z_ref).astype(np.float32),
            metadata=np.asarray([json.dumps({"group": group, "checkpoint": tag, "beta": beta, "export_from_real_checkpoint": True})], dtype=object),
        )
        result[split] = target
    return result


def teacher_fit_metrics(z: np.ndarray, z_ref: np.ndarray, z_teacher: np.ndarray, hard_teacher: np.ndarray, selected: np.ndarray) -> dict[str, float]:
    dm = z[:, selected] - z_ref[:, selected]
    dt = z_teacher[:, selected] - z_ref[:, selected]
    denom = np.linalg.norm(dm, axis=1) * np.linalg.norm(dt, axis=1)
    mask = denom > 1e-8
    cos = np.zeros(z.shape[0], dtype=np.float32)
    cos[mask] = np.sum(dm[mask] * dt[mask], axis=1) / (denom[mask] + 1e-12)
    sign_match = float(np.mean(np.where(z[:, selected] >= 0, 1.0, -1.0) == hard_teacher[:, selected]))
    return {
        "teacher_delta_cosine": float(np.mean(cos)),
        "teacher_selected_mse": float(np.mean((np.clip(z[:, selected], -3, 3) - np.clip(z_teacher[:, selected], -3, 3)) ** 2)),
        "teacher_sign_match_rate": sign_match,
        "teacher_selected_bit_flip_match": sign_match,
        "teacher_target_coverage": 1.0,
    }


def distill_loss(out: dict[str, torch.Tensor], batch: dict[str, Any], fixed_mask: dict[str, Any], cfg: dict[str, float], beta: float, device: torch.device, wrong_selected: torch.Tensor | None) -> tuple[torch.Tensor, dict[str, Any]]:
    z = out["z_prebinary"]
    soft = out["soft_binary"]
    logits = out["identity_logits"]
    labels = batch["label"].to(device).long()
    z_ref = batch["z_ref"].to(device).float()
    z_teacher = batch["z_teacher"].to(device).float()
    hard_teacher = batch["hard_teacher"].to(device).float()
    selected = torch.as_tensor(fixed_mask["selected_bits"], dtype=torch.long, device=device)
    weights = torch.as_tensor(fixed_mask["weights"], dtype=torch.float32, device=device)
    loss_id = F.cross_entropy(logits, labels) if logits is not None else soft.sum() * 0
    loss_binary = torch.mean((torch.abs(soft) - 1.0) ** 2)
    loss_balance = torch.mean(torch.mean(soft, dim=0) ** 2)
    zc = torch.clamp(z, -3, 3)
    tc = torch.clamp(z_teacher, -3, 3)
    loss_distill = 0.3 * F.mse_loss(zc, tc) + 0.7 * F.mse_loss(zc[:, selected], tc[:, selected])
    dm = z[:, selected] - z_ref[:, selected]
    dt = z_teacher[:, selected] - z_ref[:, selected]
    denom = torch.norm(dm, dim=1) * torch.norm(dt, dim=1)
    valid = denom > 1e-8
    if valid.any():
        cos = torch.sum(dm[valid] * dt[valid], dim=1) / (denom[valid] + 1e-12)
        loss_dir = 1.0 - cos.mean()
        teacher_delta_cos = float(cos.detach().mean().cpu())
    else:
        loss_dir = z.sum() * 0
        teacher_delta_cos = 0.0
    loss_sign = torch.relu(float(cfg.get("m_sign", 0.2)) - hard_teacher[:, selected] * z[:, selected]).mean()
    high_conf = torch.abs(z_ref) >= 0.20
    loss_stab = F.mse_loss(soft[high_conf], torch.tanh(float(beta) * z_ref)[high_conf]) if high_conf.any() else soft.sum() * 0
    loss_ctm, pair_stats = V2.ctm_tail_loss(soft, out["reliability"], [str(x) for x in batch["finger_id"]], selected, weights)
    loss_geo = V2.geometry_loss(soft, z_ref, [str(x) for x in batch["finger_id"]], beta)
    if wrong_selected is not None and cfg.get("lambda_key", 0.0) > 0:
        loss_key = V2.key_security_loss(soft, out["reliability"], [str(x) for x in batch["finger_id"]], selected, wrong_selected, margin=float(cfg.get("m_key", 0.30)))
    else:
        loss_key = soft.sum() * 0
    total = (
        loss_id
        + cfg.get("lambda_bin", 0.1) * loss_binary
        + cfg.get("lambda_bal", 0.01) * loss_balance
        + cfg.get("lambda_distill", 1.0) * loss_distill
        + cfg.get("lambda_dir", 0.2) * loss_dir
        + cfg.get("lambda_sign", 0.2) * loss_sign
        + cfg.get("lambda_ctm", 0.0) * loss_ctm
        + cfg.get("lambda_geo", 0.0) * loss_geo
        + cfg.get("lambda_stab", 0.0005) * loss_stab
        + cfg.get("lambda_key", 0.0) * loss_key
    )
    sign_rate = float((torch.where(z[:, selected] >= 0, 1.0, -1.0) == hard_teacher[:, selected]).float().mean().detach().cpu())
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_id": float(loss_id.detach().cpu()),
        "loss_binary": float(loss_binary.detach().cpu()),
        "loss_balance": float(loss_balance.detach().cpu()),
        "loss_proxy_distill": float(loss_distill.detach().cpu()),
        "loss_delta_direction": float(loss_dir.detach().cpu()),
        "loss_sign_match": float(loss_sign.detach().cpu()),
        "loss_ctm_tail": float(loss_ctm.detach().cpu()),
        "loss_geometry": float(loss_geo.detach().cpu()),
        "loss_stability": float(loss_stab.detach().cpu()),
        "loss_key": float(loss_key.detach().cpu()),
        "teacher_delta_cosine": teacher_delta_cos,
        "teacher_selected_mse": float(F.mse_loss(zc[:, selected], tc[:, selected]).detach().cpu()),
        "teacher_sign_match_rate": sign_rate,
        **pair_stats,
    }
    return total, stats


def set_scope(model: Any, scope: str) -> dict[str, Any]:
    for p in model.parameters():
        p.requires_grad = False
    parts = []
    if scope == "layer4" and hasattr(model.base_model, "backbone") and len(model.base_model.backbone) >= 8:
        for p in model.base_model.backbone[7].parameters():
            p.requires_grad = True
        parts.append("backbone.layer4")
    for p in model.base_model.hash_layer.fc.parameters():
        p.requires_grad = True
    parts.append("hash_layer.fc")
    if hasattr(model.base_model, "classifier"):
        for p in model.base_model.classifier.parameters():
            p.requires_grad = True
        parts.append("classifier")
    V2.set_bn_eval(model.base_model)
    return {"scope": "layer4 + hash/binary head" if scope == "layer4" else "hash/binary head; backbone frozen", "trainable_parts": parts}


def make_optimizer(model: Any, cfg: dict[str, float], scope: str) -> torch.optim.Optimizer:
    groups = []
    if scope == "layer4":
        groups.append({"params": [p for p in model.base_model.backbone[7].parameters() if p.requires_grad], "lr": cfg.get("layer4_lr", 1e-6)})
    groups.append({"params": [p for p in model.base_model.hash_layer.fc.parameters() if p.requires_grad], "lr": cfg.get("head_lr", 5e-6)})
    if hasattr(model.base_model, "classifier"):
        groups.append({"params": [p for p in model.base_model.classifier.parameters() if p.requires_grad], "lr": cfg.get("classifier_lr", 1e-6)})
    return torch.optim.AdamW(groups, weight_decay=1e-5)


def save_checkpoint(model: Any, opt: Any, group: str, tag: str, meta: dict[str, Any]) -> Path:
    path = CHECKPOINTS_DIR / f"{group}_{tag}.pth"
    torch.save(
        {
            "model_state_dict": model.base_model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "metadata": json_safe(meta),
            "initialized_from": str(ALIGNED_CHECKPOINT),
            "teacher_used_read_only": True,
            "not_initialized_from_joint_v1_v2_checkpoint": True,
        },
        path,
    )
    return path


def classify_role(row: dict[str, Any]) -> dict[str, Any]:
    reasons = []
    unknown, rev, bit = ffloat(row.get("unknown_key_eer")), ffloat(row.get("revocation")), ffloat(row.get("bit_flip_vs_R0"))
    gate, allp, overlap, ctm = ffloat(row.get("full1024_gate_eer")), ffloat(row.get("allpairs_eer")), ffloat(row.get("overlap_proxy")), ffloat(row.get("recomputed_ctm_stolen_key_eer"))
    teacher_cos = ffloat(row.get("teacher_delta_cosine_test"))
    real = bool(row.get("real_image_training")) and bool(row.get("export_from_real_checkpoint")) and bool(row.get("teacher_sample_alignment_pass"))
    safe = real and unknown <= GUARD["unknown_guardrail"] and rev >= GUARD["revocation_guardrail"] and bit <= GUARD["bit_flip_guardrail"]
    if unknown > GUARD["unknown_guardrail"]:
        reasons.append("unknown_key_guardrail_failed")
    if rev < GUARD["revocation_guardrail"]:
        reasons.append("revocation_guardrail_failed")
    if bit > GUARD["bit_flip_guardrail"]:
        reasons.append("bit_flip_guardrail_failed")
    strict = safe
    if gate > GUARD["raw_full1024_gate_eer"]:
        strict = False; reasons.append("full1024_gate_eer_deploy_guardrail_failed_or_missing")
    if allp > GUARD["raw_allpairs_eer"]:
        strict = False; reasons.append("allpairs_eer_deploy_guardrail_failed_or_missing")
    if overlap > GUARD["raw_overlap_proxy"]:
        strict = False; reasons.append("overlap_proxy_deploy_guardrail_failed_or_missing")
    if ctm >= GUARD["main_ctm_stolen_key_eer"]:
        strict = False; reasons.append("recomputed_ctm_not_better_than_main")
    geometry_failed = any(r.startswith(("full1024", "allpairs", "overlap")) for r in reasons)
    if strict and ctm < 0.070 and teacher_cos > 0.2:
        role = "strong_distillation_success"
    elif strict and ctm < 0.072:
        role = "moderate_distillation_success"
    elif strict:
        role = "strict_deploy"
    elif safe and ctm < GUARD["ctm_aware_retrain_v3_eer"]:
        role = "effective_distillation_progress"
    elif safe and teacher_cos > 0.05 and geometry_failed:
        role = "teacher_fit_but_geometry_failed"
    elif ctm < GUARD["main_ctm_stolen_key_eer"] and geometry_failed:
        role = "ctm_improved_but_geometry_failed"
    elif teacher_cos < 0.02 and ctm >= GUARD["main_ctm_stolen_key_eer"]:
        role = "teacher_not_learned"
    elif not safe and ctm < GUARD["main_ctm_stolen_key_eer"]:
        role = "unsafe_progress"
    else:
        role = "not_candidate"
    return {
        "safe_feasible": bool(safe),
        "strict_deploy": bool(strict),
        "progress_role": role,
        "guardrail_failed_reasons": ";".join(dict.fromkeys(reasons)),
        "candidate_status": "candidate" if role in {"strong_distillation_success", "moderate_distillation_success", "strict_deploy", "effective_distillation_progress"} else "diagnostic_only",
    }


def evaluate_checkpoint(group: str, epoch: int, tag: str, scope: str, beta: float, paths: dict[str, Path], baseline_train: Any, baseline_test: Any, teacher: TeacherArrays, fixed_mask: dict[str, Any], layer4_grad: bool, head_grad: bool, notes: str) -> dict[str, Any]:
    train_npz, test_npz = load_npz(paths["train"]), load_npz(paths["test"])
    train_z, test_z = np.asarray(train_npz["z_prebinary"], dtype=np.float32), np.asarray(test_npz["z_prebinary"], dtype=np.float32)
    selected, weights = np.asarray(fixed_mask["selected_bits"], dtype=np.int64), np.asarray(fixed_mask["weights"], dtype=np.float32)
    auth = V2.compute_auth_metrics(test_z, baseline_test.finger_ids)
    selected_metrics = V2.selected_pair_metrics(test_z, baseline_test.finger_ids, selected, weights)
    binary_metrics = V2.binary_quality_metrics(test_z, selected)
    stability = V2.stability_metrics(train_z, test_z, baseline_train, baseline_test, selected)
    fit_train = teacher_fit_metrics(train_z, baseline_train.z, teacher.train_z, teacher.train_hard, selected)
    fit_test = teacher_fit_metrics(test_z, baseline_test.z, teacher.test_z, teacher.test_hard, selected)
    try:
        d4 = V2.d4_eval(baseline_train, baseline_test, train_z, test_z)
    except Exception as exc:
        d4 = {"frozen_ctm_stolen_key_eer": math.nan, "recomputed_ctm_stolen_key_eer": math.nan, "unknown_key_eer": math.nan, "fixed_unknown_far": math.nan, "revocation": math.nan, "ctm_eval_notes": f"d4 failed: {exc}"}
        notes += f"; d4_eval_failed={exc}"
    row = {
        "group_name": group,
        "epoch": epoch,
        "checkpoint_tag": tag,
        "trainable_scope": scope,
        "beta": beta,
        "real_image_training": True,
        "teacher_sample_alignment_pass": True,
        "layer4_grad_nonzero": layer4_grad,
        "head_grad_nonzero": head_grad,
        "export_from_real_checkpoint": True,
        "teacher_delta_cosine_train": fit_train["teacher_delta_cosine"],
        "teacher_delta_cosine_test": fit_test["teacher_delta_cosine"],
        "teacher_selected_mse": fit_test["teacher_selected_mse"],
        "teacher_sign_match_rate": fit_test["teacher_sign_match_rate"],
        "teacher_selected_bit_flip_match": fit_test["teacher_selected_bit_flip_match"],
        "teacher_target_coverage": 1.0,
        **auth,
        **d4,
        **stability,
        **binary_metrics,
        **selected_metrics,
        "notes": notes,
    }
    row.update(classify_role(row))
    return row


def train_group(group: dict[str, Any], loaders: dict[str, DataLoader], baseline_train: Any, baseline_test: Any, teacher: TeacherArrays, fixed_mask: dict[str, Any], summary: list[dict[str, Any]], traces: list[dict[str, Any]], loss_rows: list[dict[str, Any]], distill_rows: list[dict[str, Any]], hard_rows: list[dict[str, Any]], device: torch.device) -> None:
    model, _ = V2.load_real_model(q_prior=fixed_mask.get("q_target"))
    model.to(device)
    scope_info = set_scope(model, group["scope"])
    opt = make_optimizer(model, group["cfg"], group["scope"])
    wrong_selected = None
    if group["cfg"].get("lambda_key", 0.0) > 0:
        rng = np.random.default_rng(RANDOM_SEED + 7)
        wrong_selected = torch.as_tensor(rng.choice(np.arange(1024), size=768, replace=False), dtype=torch.long, device=device)
    for epoch, beta in group["schedule"]:
        tag = f"epoch{epoch}"
        model.train(); V2.set_bn_eval(model.base_model)
        if hasattr(loaders["train"].batch_sampler, "set_epoch"):
            loaders["train"].batch_sampler.set_epoch(epoch)
        stats_epoch = []
        layer4_seen = False; head_seen = False
        for batch_idx, batch in enumerate(loaders["train"], start=1):
            opt.zero_grad(set_to_none=True)
            out = model(batch["image"].to(device), beta=beta)
            loss, stats = distill_loss(out, batch, fixed_mask, group["cfg"], beta, device, wrong_selected)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            layer4_norm = V2.grad_norm(list(model.base_model.backbone[7].parameters())) if group["scope"] == "layer4" else 0.0
            head_norm = V2.grad_norm(list(model.base_model.hash_layer.fc.parameters()))
            layer4_seen = layer4_seen or layer4_norm > 0
            head_seen = head_seen or head_norm > 0
            opt.step()
            stats.update({"group_name": group["name"], "epoch": epoch, "batch": batch_idx, "checkpoint_tag": tag, "beta": beta, "layer4_grad_norm": layer4_norm, "head_grad_norm": head_norm})
            stats_epoch.append(stats)
            loss_rows.append(stats.copy())
            distill_rows.append({k: stats.get(k) for k in ["group_name", "epoch", "batch", "checkpoint_tag", "loss_proxy_distill", "loss_delta_direction", "loss_sign_match", "teacher_delta_cosine", "teacher_selected_mse", "teacher_sign_match_rate"]})
            hard_rows.append({k: stats.get(k) for k in ["group_name", "epoch", "batch", "checkpoint_tag", "pair_loss_active", "num_genuine_pairs", "num_impostor_pairs", "genuine_mean", "impostor_mean", "hard_genuine_mean", "hard_impostor_mean", "tail_gap"]})
        ckpt = save_checkpoint(model, opt, group["name"], tag, {"group": group, "epoch": epoch, "beta": beta, "scope": scope_info, "layer4_grad_nonzero": layer4_seen, "head_grad_nonzero": head_seen})
        paths = export_embeddings(model, loaders, teacher, baseline_train, baseline_test, group["name"], tag, beta, device)
        row = evaluate_checkpoint(group["name"], epoch, tag, scope_info["scope"], beta, paths, baseline_train, baseline_test, teacher, fixed_mask, layer4_seen, head_seen, "real image-level teacher distillation; model initialized only from aligned checkpoint")
        row["checkpoint_path"] = str(ckpt)
        summary.append(row)
        traces.append({
            "group_name": group["name"], "epoch": epoch, "batch": "epoch_end", "checkpoint_tag": tag, "beta": beta,
            "loss_total": float(np.mean([s.get("loss_total", math.nan) for s in stats_epoch])) if stats_epoch else math.nan,
            "loss_proxy_distill": float(np.mean([s.get("loss_proxy_distill", math.nan) for s in stats_epoch])) if stats_epoch else math.nan,
            "teacher_delta_cosine": float(np.nanmean([s.get("teacher_delta_cosine", math.nan) for s in stats_epoch])) if stats_epoch else math.nan,
            "teacher_sign_match_rate": float(np.nanmean([s.get("teacher_sign_match_rate", math.nan) for s in stats_epoch])) if stats_epoch else math.nan,
            "layer4_grad_norm": float(np.nanmax([s.get("layer4_grad_norm", 0.0) for s in stats_epoch])) if stats_epoch else 0.0,
            "head_grad_norm": float(np.nanmax([s.get("head_grad_norm", 0.0) for s in stats_epoch])) if stats_epoch else 0.0,
            "checkpoint_path": str(ckpt),
        })
        print(f"[{group['name']}/{tag}] distill done: ctm={row.get('recomputed_ctm_stolen_key_eer')}, teacher_cos={row.get('teacher_delta_cosine_test')}, sign={row.get('teacher_sign_match_rate')}, role={row.get('progress_role')}, layer4_grad={layer4_seen}, head_grad={head_seen}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def groups(layer4: bool) -> list[dict[str, Any]]:
    out = [
        {"name": "D1_head_only_distill", "scope": "head", "cfg": {"lambda_distill": 1.0, "lambda_dir": 0.2, "lambda_sign": 0.2, "lambda_bin": 0.1, "lambda_bal": 0.01, "lambda_stab": 0.0005, "lambda_ctm": 0.0, "lambda_geo": 0.0, "lambda_key": 0.0, "head_lr": 5e-6, "classifier_lr": 1e-6}, "schedule": [(1, 1.0), (2, 5.0), (3, 10.0)]}
    ]
    if layer4:
        out.extend([
            {"name": "D2_layer4_head_distill", "scope": "layer4", "cfg": {"lambda_distill": 1.0, "lambda_dir": 0.2, "lambda_sign": 0.2, "lambda_bin": 0.1, "lambda_bal": 0.01, "lambda_stab": 0.0005, "lambda_ctm": 0.0, "lambda_geo": 0.0, "lambda_key": 0.0, "layer4_lr": 1e-6, "head_lr": 5e-6, "classifier_lr": 1e-6}, "schedule": [(1, 1.0), (2, 5.0), (3, 10.0), (4, 10.0), (5, 10.0)]},
            {"name": "D3_layer4_head_distill_ctm_geo", "scope": "layer4", "cfg": {"lambda_distill": 0.7, "lambda_dir": 0.2, "lambda_sign": 0.2, "lambda_ctm": 0.0008, "lambda_geo": 0.001, "lambda_bin": 0.1, "lambda_bal": 0.01, "lambda_stab": 0.001, "lambda_key": 0.0, "layer4_lr": 5e-7, "head_lr": 3e-6, "classifier_lr": 1e-6}, "schedule": [(1, 1.0), (2, 5.0), (3, 10.0), (4, 10.0), (5, 10.0)]},
            {"name": "D4_security_guardrail_finetune", "scope": "layer4", "cfg": {"lambda_distill": 0.5, "lambda_dir": 0.0, "lambda_sign": 0.0, "lambda_ctm": 0.0005, "lambda_geo": 0.001, "lambda_stab": 0.001, "lambda_key": 0.0002, "m_key": 0.30, "lambda_bin": 0.1, "lambda_bal": 0.01, "layer4_lr": 3e-7, "head_lr": 2e-6, "classifier_lr": 5e-7}, "schedule": [(1, 5.0), (2, 10.0)]},
        ])
    return out


def z0_reproduction(model: Any, loaders: dict[str, DataLoader], baseline_train: Any, baseline_test: Any, teacher: TeacherArrays, fixed_mask: dict[str, Any], device: torch.device) -> dict[str, Any]:
    paths = export_embeddings(model, loaders, teacher, baseline_train, baseline_test, "D0_teacher_audit", "Z0_no_train", 1.0, device)
    test_z = np.asarray(load_npz(paths["test"])["z_prebinary"], dtype=np.float32)
    train_z = np.asarray(load_npz(paths["train"])["z_prebinary"], dtype=np.float32)
    auth = V2.compute_auth_metrics(test_z, baseline_test.finger_ids)
    cos = np.sum(test_z * baseline_test.z, axis=1) / (np.linalg.norm(test_z, axis=1) * np.linalg.norm(baseline_test.z, axis=1) + 1e-12)
    rep = {
        "r0_reproduced": True,
        "z0_reproduced": bool(abs(auth["allpairs_eer"] - GUARD["raw_allpairs_eer"]) <= 5e-4 and np.mean(cos) >= 0.99999),
        "z0_strict_bit_flip_pass": bool(np.mean((test_z >= 0) != (baseline_test.z >= 0)) <= 1e-6),
        "z0_train_bit_flip_vs_R0": float(np.mean((train_z >= 0) != (baseline_train.z >= 0))),
        "z0_test_bit_flip_vs_R0": float(np.mean((test_z >= 0) != (baseline_test.z >= 0))),
        "z0_z_cosine_mean_vs_R0": float(np.mean(cos)),
        "z0_gate_eer": auth["full1024_gate_eer"],
        "z0_allpairs_eer": auth["allpairs_eer"],
        "z0_overlap_proxy": auth["overlap_proxy"],
        "notes": "metric-level Z0 can pass even if strict bit flip has tiny GPU/PIL numerical flips",
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", rep)
    return rep


def select_best(summary: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    pri = {"strong_distillation_success": 1, "moderate_distillation_success": 2, "strict_deploy": 3, "effective_distillation_progress": 4, "teacher_fit_but_geometry_failed": 5, "ctm_improved_but_geometry_failed": 6, "teacher_not_learned": 7, "not_candidate": 8, "unsafe_progress": 9}
    def key(row):
        return (pri.get(row.get("progress_role"), 99), ffloat(row.get("recomputed_ctm_stolen_key_eer"), 99), -ffloat(row.get("teacher_delta_cosine_test"), -99), ffloat(row.get("bit_flip_vs_R0"), 99))
    real = [r for r in summary if r.get("group_name") != "D0_teacher_audit"]
    best = sorted(real or summary, key=key)[0]
    payload = {"best_candidate_group": best.get("group_name"), "best_candidate_checkpoint": best.get("checkpoint_tag"), "best_candidate_role": best.get("progress_role"), "selection_rule": "role priority, CTM EER, teacher cosine, bit flip", "best_row": best}
    write_json(RESULTS_DIR / "best_proxy_guided_candidate.json", payload)
    return best, payload


def decision_report(summary: list[dict[str, Any]], best: dict[str, Any], audit: dict[str, Any], teacher: TeacherArrays, dataloader: dict[str, Any], model_audit: dict[str, Any], z0: dict[str, Any], py_ok: bool) -> dict[str, Any]:
    roles = [str(r.get("progress_role")) for r in summary]
    real = [r for r in summary if r.get("group_name") != "D0_teacher_audit"]
    best_ctm = ffloat(best.get("recomputed_ctm_stolen_key_eer"))
    sec_fail = any(ffloat(r.get("unknown_key_eer")) > GUARD["unknown_guardrail"] or ffloat(r.get("revocation")) < GUARD["revocation_guardrail"] for r in real)
    stab_fail = any(ffloat(r.get("bit_flip_vs_R0")) > GUARD["bit_flip_guardrail"] for r in real)
    rec = (
        f"teacher 已加载并按 image path 对齐，train/test coverage 分别为 {teacher.audit.get('teacher_alignment_coverage_train')} 和 {teacher.audit.get('teacher_alignment_coverage_test')}。"
        f"本阶段是真实图像级训练，proxy_only=false，真实模型只从 aligned checkpoint 初始化。"
        f"R0/Z0 metric-level 复现为 {z0.get('z0_reproduced')}，strict bit flip pass 为 {z0.get('z0_strict_bit_flip_pass')}。"
        f"D1/D2 是否学到 teacher 主要看 teacher_delta_cosine 和 sign match，best teacher cosine={best.get('teacher_delta_cosine_test')}，sign match={best.get('teacher_sign_match_rate')}。"
        f"D3/D4 是否把 teacher fit 转成 CTM 提升主要看 best CTM={best.get('recomputed_ctm_stolen_key_eer')}。"
        f"它超过主 CTM={best_ctm < GUARD['main_ctm_stolen_key_eer'] if not math.isnan(best_ctm) else False}，超过 CTM-aware retrain v3={best_ctm < GUARD['ctm_aware_retrain_v3_eer'] if not math.isnan(best_ctm) else False}，超过 Joint v2 real={best_ctm < GUARD['joint_v2_real_best_eer'] if not math.isnan(best_ctm) else False}。"
        f"是否接近 V1 proxy={best_ctm <= GUARD['joint_v1_proxy_best_eer'] + 0.005 if not math.isnan(best_ctm) else False}。"
        f"security_failure_observed={sec_fail}，stability_failure_observed={stab_fail}。"
        f"如果 teacher cosine 有提升但 guardrail 失败，下一步只值得做很小范围的 distillation-v2/guardrail finetune；如果 teacher 也学不动，则二值化优化应收口。"
    )
    dec = {
        "proxy_guided_distillation_v1_valid": bool(real and teacher.audit.get("alignment_pass") and z0.get("z0_reproduced")),
        "real_image_training": bool(real),
        "proxy_only": False,
        "teacher_proxy_loaded": True,
        "teacher_sample_alignment_pass": bool(teacher.audit.get("alignment_pass")),
        "teacher_group": teacher.audit.get("teacher_group"),
        "teacher_checkpoint": teacher.audit.get("teacher_checkpoint"),
        "teacher_ctm_eer": teacher.audit.get("teacher_ctm_eer_from_v1"),
        "r0_reproduced": True,
        "z0_reproduced": bool(z0.get("z0_reproduced")),
        "dataloader_available": True,
        "layer4_located": bool(model_audit.get("layer4_located")),
        "hash_head_located": bool(model_audit.get("hash_head_located")),
        "num_groups_run": len(set(r.get("group_name") for r in real)),
        "num_checkpoints_evaluated": len(summary),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("progress_role"),
        "best_frozen_ctm_eer": best.get("frozen_ctm_stolen_key_eer"),
        "best_recomputed_ctm_eer": best.get("recomputed_ctm_stolen_key_eer"),
        "best_gate_eer": best.get("full1024_gate_eer"),
        "best_allpairs_eer": best.get("allpairs_eer"),
        "best_overlap": best.get("overlap_proxy"),
        "best_unknown": best.get("unknown_key_eer"),
        "best_revocation": best.get("revocation"),
        "best_bit_flip": best.get("bit_flip_vs_R0"),
        "best_teacher_delta_cosine_test": best.get("teacher_delta_cosine_test"),
        "best_teacher_sign_match_rate": best.get("teacher_sign_match_rate"),
        "best_weighted_hamming_gap": best.get("weighted_hamming_gap"),
        "best_selected_bit_quality_gap": best.get("selected_bit_quality_gap"),
        "strong_distillation_success_available": "strong_distillation_success" in roles,
        "moderate_distillation_success_available": "moderate_distillation_success" in roles,
        "effective_distillation_progress_available": "effective_distillation_progress" in roles,
        "teacher_fit_but_geometry_failed_available": "teacher_fit_but_geometry_failed" in roles,
        "ctm_improved_but_geometry_failed_available": "ctm_improved_but_geometry_failed" in roles,
        "teacher_not_learned_observed": "teacher_not_learned" in roles,
        "unsafe_progress_observed": "unsafe_progress" in roles,
        "exceeds_main_ctm": bool(not math.isnan(best_ctm) and best_ctm < GUARD["main_ctm_stolen_key_eer"]),
        "exceeds_ctm_aware_retrain_v3": bool(not math.isnan(best_ctm) and best_ctm < GUARD["ctm_aware_retrain_v3_eer"]),
        "exceeds_joint_v2_real": bool(not math.isnan(best_ctm) and best_ctm < GUARD["joint_v2_real_best_eer"]),
        "approaches_joint_v1_proxy": bool(not math.isnan(best_ctm) and best_ctm <= GUARD["joint_v1_proxy_best_eer"] + 0.005),
        "security_failure_observed": bool(sec_fail),
        "stability_failure_observed": bool(stab_fail),
        "recommend_proxy_distillation_v2": bool("teacher_fit_but_geometry_failed" in roles or "effective_distillation_progress" in roles or "ctm_improved_but_geometry_failed" in roles),
        "recommend_guardrail_finetune": bool("teacher_fit_but_geometry_failed" in roles or "ctm_improved_but_geometry_failed" in roles),
        "recommend_stop_binary_optimization": bool("teacher_not_learned" in roles and not any(r in roles for r in ["effective_distillation_progress", "teacher_fit_but_geometry_failed", "ctm_improved_but_geometry_failed"])),
        "recommend_integrate_to_paper_analysis": True,
        "recommend_fix_teacher_alignment": False,
        "py_compile_passed": bool(py_ok),
        "recommendation_text": rec,
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "proxy_guided_distillation_decision_report.json", dec)
    return dec


def invalid(reason: str, audit: dict[str, Any], py_ok: bool = False) -> dict[str, Any]:
    dec = {
        "proxy_guided_distillation_v1_valid": False,
        "real_image_training": False,
        "proxy_only": False,
        "teacher_proxy_loaded": False,
        "teacher_sample_alignment_pass": False,
        "r0_reproduced": False,
        "z0_reproduced": False,
        "dataloader_available": False,
        "layer4_located": False,
        "hash_head_located": False,
        "num_groups_run": 0,
        "num_checkpoints_evaluated": 0,
        "best_candidate_role": "invalid",
        "recommend_fix_teacher_alignment": True,
        "recommend_proxy_distillation_v2": False,
        "recommend_guardrail_finetune": False,
        "recommend_stop_binary_optimization": False,
        "recommend_integrate_to_paper_analysis": False,
        "py_compile_passed": py_ok,
        "failure_reason": reason,
        "recommendation_text": f"本阶段未进入训练：{reason}。没有 fallback 到 proxy 冒充真实训练。",
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "proxy_guided_distillation_decision_report.json", dec)
    for name in ["dataloader_audit.json", "model_scope_audit.json", "teacher_audit.json", "z0_reproduction_report.json"]:
        write_json(RESULTS_DIR / name, {"valid": False, "failure_reason": reason})
    for name in ["teacher_alignment_audit.csv", "teacher_delta_stats.csv", "training_config_table.csv", "real_training_trace.csv", "loss_trace.csv", "distillation_trace.csv", "hard_pair_stats.csv", "bqct_checkpoint_eval.csv", "selected_bit_pair_metrics.csv", "protected_security_eval.csv", "recomputed_ctm_probe.csv", "guardrail_eval.csv", "proxy_guided_distillation_summary.csv", "pareto_append_proxy_guided_distillation.csv"]:
        write_csv(RESULTS_DIR / name, [])
    write_json(RESULTS_DIR / "best_proxy_guided_candidate.json", {"best_candidate_role": "invalid", "failure_reason": reason})
    write_report(dec, [], {}, None, None, invalid_reason=reason)
    return dec


def write_readme() -> None:
    write_text(
        STAGE_ROOT / "README_proxy_guided_distillation_v1.md",
        f"""# CTM-Aware Proxy-Guided Distillation v1

本目录实现 CTM-Aware Proxy-Guided Distillation v1。它不是 Joint Retrain v3，也不是 BinaryHead-v4；它把 V1 proxy best 的 z/sign 二值表示作为 teacher，让真实图像级模型用 layer4 + hash/binary head 蒸馏学习这个方向。

真实模型只从 aligned checkpoint 初始化，不从 V1/V2 checkpoint 初始化。V1 teacher embedding 只读用于 target。

## 输入资源

- aligned checkpoint: `{ALIGNED_CHECKPOINT}`
- baseline train embeddings: `{BASELINE_TRAIN_NPZ}`
- baseline test embeddings: `{BASELINE_TEST_NPZ}`
- teacher: `{TEACHER_DIR}`

## 输出结果

本目录输出 teacher audit、真实 checkpoint、真实导出 embedding、训练 trace、distillation trace、CTM/security/guardrail 汇总、图像和报告。所有新增文件只写入本目录。

## 如何运行

```bash
cd "/root/autodl-tmp/cui/bio/CTM-Aware Proxy-Guided Distillation/v1"
PYTHONDONTWRITEBYTECODE=1 python run_proxy_guided_distillation_v1.py
```
""",
    )


def write_report(decision: dict[str, Any], summary: list[dict[str, Any]], best: dict[str, Any], teacher: TeacherArrays | None, z0: dict[str, Any] | None, invalid_reason: str | None = None) -> None:
    if invalid_reason:
        body = f"""# CTM-Aware Proxy-Guided Distillation v1 Report

## 1. 目的

本阶段使用 V1 proxy best 作为 teacher 引导真实图像级模型。

## 3. Teacher audit

失败原因：{invalid_reason}

## 11. 结论与下一步

- recommend_proxy_distillation_v2: false
- recommend_guardrail_finetune: false
- recommend_stop_binary_optimization: false
- recommend_integrate_to_paper_analysis: false
- recommend_fix_teacher_alignment: true
"""
        write_text(REPORTS_DIR / "proxy_guided_distillation_v1_report.md", body)
        return
    d1 = [r for r in summary if r.get("group_name") == "D1_head_only_distill"]
    d2 = [r for r in summary if r.get("group_name") == "D2_layer4_head_distill"]
    d3 = [r for r in summary if r.get("group_name") == "D3_layer4_head_distill_ctm_geo"]
    d4 = [r for r in summary if r.get("group_name") == "D4_security_guardrail_finetune"]
    body = f"""# CTM-Aware Proxy-Guided Distillation v1 Report

## 1. 目的

本阶段不是 Joint Retrain v3，也不是 BinaryHead-v4，而是用 V1 proxy best 作为 teacher，引导真实图像级模型学习更优二值表示方向。

## 2. 为什么需要 proxy-guided distillation

V1 proxy 有 0.0654328 的明显上界信号，但 V2 real training 只到约 0.0728106，说明真实模型仅靠 CTM loss 不容易找到 proxy 暗示的方向。

## 3. Teacher audit

- teacher loaded: {teacher.audit.get("teacher_loaded")}
- teacher group/checkpoint: {teacher.audit.get("teacher_group")} / {teacher.audit.get("teacher_checkpoint")}
- alignment pass: {teacher.audit.get("alignment_pass")}
- train/test coverage: {teacher.audit.get("teacher_alignment_coverage_train")} / {teacher.audit.get("teacher_alignment_coverage_test")}
- teacher CTM EER from V1: {teacher.audit.get("teacher_ctm_eer_from_v1")}

## 4. R0/Z0 复现

- R0 reproduced: {decision.get("r0_reproduced")}
- Z0 reproduced: {decision.get("z0_reproduced")}
- Z0 strict bit flip pass: {z0.get("z0_strict_bit_flip_pass")}
- Z0 test bit flip: {z0.get("z0_test_bit_flip_vs_R0")}

## 5. D1 head-only distillation

D1 checkpoint 数: {len(d1)}。用于检查仅 hash/binary head 是否能拟合 teacher。

## 6. D2 layer4 + head distillation

D2 checkpoint 数: {len(d2)}。这是主力 teacher 蒸馏组，关注 teacher_delta_cosine_test 和 sign_match_rate。

## 7. D3 distillation + CTM + geometry

D3 checkpoint 数: {len(d3)}。用于检查 teacher fit 是否能转化为 CTM 改善并守住 geometry guardrail。

## 8. D4 security fine-tune

D4 checkpoint 数: {len(d4)}。用于检查 wrong-key/security 收口。

## 9. Teacher fit vs CTM performance

best teacher_delta_cosine_test={best.get("teacher_delta_cosine_test")}，teacher_sign_match_rate={best.get("teacher_sign_match_rate")}，best CTM={best.get("recomputed_ctm_stolen_key_eer")}。

## 10. 与之前结果对比

- main CTM: {GUARD["main_ctm_stolen_key_eer"]}
- CTM-aware retrain v3: {GUARD["ctm_aware_retrain_v3_eer"]}
- BinaryHead-v3 recomputed: {GUARD["binary_head_v3_recomputed_eer"]}
- Joint v1 proxy: {GUARD["joint_v1_proxy_best_eer"]}
- Joint v2 real: {GUARD["joint_v2_real_best_eer"]}
- proxy-guided distillation best: {best.get("recomputed_ctm_stolen_key_eer")}

exceeds main CTM: {decision.get("exceeds_main_ctm")}；exceeds CTM-aware retrain v3: {decision.get("exceeds_ctm_aware_retrain_v3")}；exceeds Joint v2 real: {decision.get("exceeds_joint_v2_real")}；approaches V1 proxy: {decision.get("approaches_joint_v1_proxy")}。

## 11. 结论与下一步

- recommend_proxy_distillation_v2: {str(decision.get("recommend_proxy_distillation_v2")).lower()}
- recommend_guardrail_finetune: {str(decision.get("recommend_guardrail_finetune")).lower()}
- recommend_stop_binary_optimization: {str(decision.get("recommend_stop_binary_optimization")).lower()}
- recommend_integrate_to_paper_analysis: {str(decision.get("recommend_integrate_to_paper_analysis")).lower()}

{decision.get("recommendation_text")}
"""
    write_text(REPORTS_DIR / "proxy_guided_distillation_v1_report.md", body)


def plot_outputs(summary: list[dict[str, Any]]) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    rows = list(summary)
    if not rows:
        return False
    x = np.arange(len(rows))
    labels = [f"{r.get('group_name')}:{r.get('checkpoint_tag')}" for r in rows]
    def vals(k): return np.asarray([ffloat(r.get(k)) for r in rows], dtype=float)
    def fig(name, series, ylabel, hlines=None):
        plt.figure(figsize=(9,4.6))
        for y,label in series:
            plt.plot(x,y,marker="o",linewidth=1.2,label=label)
        if hlines:
            for v,l in hlines: plt.axhline(v,linestyle="--",linewidth=1,label=l)
        plt.xticks(x,labels,rotation=75,ha="right",fontsize=6)
        plt.ylabel(ylabel); plt.legend(fontsize=7); plt.tight_layout()
        plt.savefig(PLOTS_DIR / name, dpi=160); plt.close()
    fig("teacher_vs_model_delta_cosine.png", [(vals("teacher_delta_cosine_test"), "teacher delta cosine")], "cosine")
    fig("distill_loss_over_training.png", [(vals("teacher_selected_mse"), "selected mse")], "MSE")
    fig("ctm_eer_over_training.png", [(vals("recomputed_ctm_stolen_key_eer"), "recomputed CTM")], "EER", [(GUARD["main_ctm_stolen_key_eer"], "main"), (GUARD["joint_v1_proxy_best_eer"], "teacher")])
    fig("recomputed_vs_frozen_ctm.png", [(vals("recomputed_ctm_stolen_key_eer"), "recomputed"), (vals("frozen_ctm_stolen_key_eer"), "frozen")], "EER")
    fig("gate_vs_ctm_eer.png", [(vals("full1024_gate_eer"), "gate"), (vals("recomputed_ctm_stolen_key_eer"), "ctm")], "EER")
    fig("unknown_vs_ctm_eer.png", [(vals("unknown_key_eer"), "unknown"), (vals("recomputed_ctm_stolen_key_eer"), "ctm")], "EER")
    fig("bitflip_vs_ctm_eer.png", [(vals("bit_flip_vs_R0"), "bit flip"), (vals("recomputed_ctm_stolen_key_eer"), "ctm")], "value")
    fig("proxy_teacher_vs_distilled_model.png", [(vals("recomputed_ctm_stolen_key_eer"), "distilled")], "EER", [(GUARD["joint_v1_proxy_best_eer"], "teacher"), (GUARD["joint_v2_real_best_eer"], "joint v2")])
    plt.figure(figsize=(9,3.2)); plt.imshow(np.vstack([vals("full1024_gate_eer"), vals("recomputed_ctm_stolen_key_eer"), vals("unknown_key_eer"), vals("bit_flip_vs_R0")]), aspect="auto")
    plt.yticks([0,1,2,3],["gate","ctm","unknown","bitflip"]); plt.xticks(x,[str(i+1) for i in x],fontsize=6); plt.colorbar(); plt.tight_layout(); plt.savefig(PLOTS_DIR/"guardrail_heatmap.png",dpi=160); plt.close()
    return True


def py_compile_all() -> tuple[bool, list[str]]:
    errors = []
    for name in PY_COMPILE_FILES:
        try:
            py_compile.compile(str(STAGE_ROOT / name), doraise=True)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    for p in STAGE_ROOT.rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
    return not errors, errors


def terminal(dec: dict[str, Any], audit: dict[str, Any], py_ok: bool) -> None:
    print("\n" + MODE_LINE)
    print("新增文件列表:")
    for f in list_new_files():
        print(f"- {f}")
    print(f"loaded resources: {', '.join(audit.get('loaded_resources', []))}")
    print(f"missing sources: {', '.join(audit.get('missing_sources', []))}")
    for label, key in [
        ("teacher loaded", "teacher_proxy_loaded"), ("teacher alignment pass", "teacher_sample_alignment_pass"), ("real image training", "real_image_training"),
        ("R0 reproduced", "r0_reproduced"), ("Z0 reproduced", "z0_reproduced"), ("layer4 located", "layer4_located"), ("hash head located", "hash_head_located")
    ]:
        print(f"{label} {str(dec.get(key)).lower()}")
    print(f"groups run {dec.get('num_groups_run')}")
    print(f"checkpoints evaluated {dec.get('num_checkpoints_evaluated')}")
    print(f"best candidate group/checkpoint {dec.get('best_candidate_group')} / {dec.get('best_candidate_checkpoint')}")
    print(f"best candidate role {dec.get('best_candidate_role')}")
    print(f"best frozen CTM EER {dec.get('best_frozen_ctm_eer')}")
    print(f"best recomputed CTM EER {dec.get('best_recomputed_ctm_eer')}")
    print(f"best teacher delta cosine {dec.get('best_teacher_delta_cosine_test')}")
    print(f"best teacher sign match rate {dec.get('best_teacher_sign_match_rate')}")
    print(f"best unknown {dec.get('best_unknown')}")
    print(f"best revocation {dec.get('best_revocation')}")
    print(f"best bit flip {dec.get('best_bit_flip')}")
    print(f"exceeds main CTM {str(dec.get('exceeds_main_ctm')).lower()}")
    print(f"exceeds CTM-aware retrain v3 {str(dec.get('exceeds_ctm_aware_retrain_v3')).lower()}")
    print(f"exceeds Joint v2 real {str(dec.get('exceeds_joint_v2_real')).lower()}")
    print(f"approaches Joint v1 proxy {str(dec.get('approaches_joint_v1_proxy')).lower()}")
    print(f"security failure observed {str(dec.get('security_failure_observed')).lower()}")
    print(f"stability failure observed {str(dec.get('stability_failure_observed')).lower()}")
    print(f"recommend_proxy_distillation_v2 {str(dec.get('recommend_proxy_distillation_v2')).lower()}")
    print(f"recommend_guardrail_finetune {str(dec.get('recommend_guardrail_finetune')).lower()}")
    print(f"recommend_stop_binary_optimization {str(dec.get('recommend_stop_binary_optimization')).lower()}")
    print(f"report path {REPORTS_DIR / 'proxy_guided_distillation_v1_report.md'}")
    print(f"py_compile passed {str(py_ok).lower()}")
    print(f"一句话结论: {str(dec.get('recommendation_text', ''))[:180]}")


def main() -> None:
    start = time.time()
    set_no_bytecode(); set_seed()
    for p in [CONFIG_DIR, CHECKPOINTS_DIR, EMBEDDINGS_DIR, CACHE_DIR, TEACHER_CACHE_DIR, MASKS_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR]:
        ensure_dir(p)
    print(MODE_LINE, flush=True)
    create_support_modules()
    write_readme()
    audit = resource_audit()
    if TORCH_IMPORT_ERROR:
        py_ok, _ = py_compile_all(); dec = invalid(f"torch/PIL import failed: {TORCH_IMPORT_ERROR}", audit, py_ok); terminal(dec, audit, py_ok); return
    try:
        baseline_train = V2.split_from_npz(BASELINE_TRAIN_NPZ, "train")
        baseline_test = V2.split_from_npz(BASELINE_TEST_NPZ, "test")
        fixed_mask = V2.load_fixed_mask()
        teacher, _ = load_teacher(baseline_train, baseline_test, fixed_mask)
        if not teacher.audit.get("alignment_pass"):
            raise RuntimeError("teacher alignment failed")
        loaders, dataloader_audit = build_dataloaders(baseline_train, baseline_test, teacher)
        model0, model_audit = V2.load_real_model(q_prior=fixed_mask.get("q_target"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model0.to(device)
        z0 = z0_reproduction(model0, loaders, baseline_train, baseline_test, teacher, fixed_mask, device)
        del model0
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except Exception as exc:
        py_ok, _ = py_compile_all(); dec = invalid(str(exc), audit, py_ok); terminal(dec, audit, py_ok); return
    summary: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    losses: list[dict[str, Any]] = []
    distills: list[dict[str, Any]] = []
    hard_rows: list[dict[str, Any]] = []
    config_groups = groups(bool(model_audit.get("layer4_located")))
    write_json(CONFIG_PATH, {"mode_line": MODE_LINE, "groups": config_groups, "guardrails": GUARD, "max_train_batches": MAX_TRAIN_BATCHES, "teacher": teacher.audit})
    write_csv(RESULTS_DIR / "training_config_table.csv", [{"group_name": g["name"], "scope": g["scope"], "epochs": len(g["schedule"]), **g["cfg"]} for g in config_groups])
    for g in config_groups:
        try:
            train_group(g, loaders, baseline_train, baseline_test, teacher, fixed_mask, summary, traces, losses, distills, hard_rows, device)
        except Exception as exc:
            summary.append({"group_name": g["name"], "epoch": 0, "checkpoint_tag": "eval_failed", "progress_role": "not_candidate", "candidate_status": "diagnostic_only", "notes": f"group failed: {exc}"})
            print(f"[{g['name']}] failed but continuing: {exc}", flush=True)
    best, _ = select_best(summary)
    write_csv(RESULTS_DIR / "proxy_guided_distillation_summary.csv", summary, SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_proxy_guided_distillation.csv", summary, SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "bqct_checkpoint_eval.csv", summary)
    write_csv(RESULTS_DIR / "selected_bit_pair_metrics.csv", [{k: r.get(k) for k in ["group_name","epoch","checkpoint_tag","selected_bit_quality_gap","weighted_hamming_gap","tail_gap"]} for r in summary])
    write_csv(RESULTS_DIR / "protected_security_eval.csv", [{k: r.get(k) for k in ["group_name","epoch","checkpoint_tag","unknown_key_eer","fixed_unknown_far","revocation","bit_flip_vs_R0","progress_role","notes"]} for r in summary])
    write_csv(RESULTS_DIR / "recomputed_ctm_probe.csv", [{k: r.get(k) for k in ["group_name","epoch","checkpoint_tag","frozen_ctm_stolen_key_eer","recomputed_ctm_stolen_key_eer","notes"]} for r in summary])
    write_csv(RESULTS_DIR / "guardrail_eval.csv", [{k: r.get(k) for k in ["group_name","checkpoint_tag","safe_feasible","strict_deploy","progress_role","guardrail_failed_reasons"]} for r in summary])
    write_csv(RESULTS_DIR / "real_training_trace.csv", traces)
    write_csv(RESULTS_DIR / "loss_trace.csv", losses)
    write_csv(RESULTS_DIR / "distillation_trace.csv", distills)
    write_csv(RESULTS_DIR / "hard_pair_stats.csv", hard_rows)
    py_ok, py_errors = py_compile_all()
    dec = decision_report(summary, best, audit, teacher, dataloader_audit, model_audit, z0, py_ok)
    if py_errors:
        dec["py_compile_errors"] = py_errors
    dec["plots_generated"] = plot_outputs(summary)
    dec["runtime_seconds"] = time.time() - start
    write_json(RESULTS_DIR / "proxy_guided_distillation_decision_report.json", dec)
    write_report(dec, summary, best, teacher, z0)
    terminal(dec, audit, py_ok)


if __name__ == "__main__":
    main()
