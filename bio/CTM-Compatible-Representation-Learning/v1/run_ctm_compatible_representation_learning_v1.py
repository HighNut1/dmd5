from __future__ import annotations

import csv
import json
import math
import os
import py_compile
import random
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = repr(exc)
else:
    TORCH_IMPORT_ERROR = None

from arcface_loss import ArcFaceLoss
from ctm_mask_loader_repr import load_ctm_mask
from evaluate_feature_z_binary_spaces import evaluate_spaces
from evaluate_repr_security import d4_eval
from feature_space_diagnostics import classify_bottleneck
from model_wrapper_repr import load_real_model
from real_image_dataset_builder_repr import SplitArrays, build_dataloaders, load_npz_split
from representation_losses import compute_representation_loss
from select_repr_candidate import select_best
from supcon_loss import SupConLoss
from trainable_scope_repr import grad_norm, make_optimizer, set_bn_eval, set_trainable_scope


MODE_LINE = (
    "CTM-COMPATIBLE-REPRESENTATION-LEARNING-V1 MODE: representation-level retraining with "
    "ArcFace/SupCon/hard mining before CTM-compatible fine-tune; real image-level training; "
    "security/stability guarded; no old-directory writes."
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
CONFIG_PATH = CONFIG_DIR / "ctm_compatible_representation_learning_v1_config.json"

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
]
STAGEA_ROOT = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA"
PER_BIT_TARGET = BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "per_bit_quality_target.csv"

REFERENCE_FILES = {
    "aligned_checkpoint": ALIGNED_CHECKPOINT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "final_d4_dir": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze",
    "final_d4_config": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_config.json",
    "final_d4_selected_bits_audit": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_selected_bits_audit.csv",
    "stageA_summary": STAGEA_ROOT / "results" / "stageA_summary.csv",
    "stageA_full1024": STAGEA_ROOT / "results" / "full1024_eval.csv",
    "stageA_allpairs": STAGEA_ROOT / "results" / "allpairs_tail_eval.csv",
    "stageA_per_bit": STAGEA_ROOT / "results" / "per_bit_quality.csv",
    "stageA_frozen_d4": STAGEA_ROOT / "results" / "frozen_d4_eval.csv",
    "stageA_recomputed_d4": STAGEA_ROOT / "results" / "recomputed_d4_eval.csv",
    "bqct_extended_master": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    "bqct_guardrail": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_guardrail_table.csv",
    "bqct_role": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_role_table.csv",
    "baseline_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    "best_ctm_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    "global_vs_selected": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "global_vs_selected_bit_quality.csv",
    "pareto_master": BIO_ROOT / "Pareto-Analysis" / "results" / "pareto_master_table_v1_2.csv",
    "final_candidate_table": BIO_ROOT / "Paper-Results-Finalization" / "results" / "final_candidate_table.csv",
    "ctm_aware_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_decision_report.json",
    "binary_head_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "binary_head_v3_decision_report.json",
    "joint_v2_decision": BIO_ROOT / "CTM-Aware Joint Binary Retrain" / "v2" / "results" / "joint_retrain_v2_decision_report.json",
    "proxy_distillation_decision": BIO_ROOT / "CTM-Aware Proxy-Guided Distillation" / "v1" / "results" / "proxy_guided_distillation_decision_report.json",
    "per_bit_quality_target": PER_BIT_TARGET,
}

GUARD = {
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "binary_head_v3_recomputed_eer": 0.07275862068965516,
    "joint_v2_real_best_eer": 0.07281061850027366,
    "proxy_distillation_best_eer": 0.07341269841269842,
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
    "r0_selected_bit_quality_gap": 0.43661274332468797,
    "r0_weighted_hamming_gap": 0.28913826828261524,
}

PY_COMPILE_FILES = [
    "run_ctm_compatible_representation_learning_v1.py",
    "load_representation_resources.py",
    "real_image_dataset_builder_repr.py",
    "model_wrapper_repr.py",
    "trainable_scope_repr.py",
    "identity_balanced_sampler_repr.py",
    "arcface_loss.py",
    "supcon_loss.py",
    "hard_mining_loss.py",
    "binary_regularization_loss.py",
    "ctm_compatible_loss.py",
    "geometry_preserve_loss_repr.py",
    "representation_losses.py",
    "ctm_mask_loader_repr.py",
    "feature_space_diagnostics.py",
    "train_representation_learning_v1.py",
    "export_repr_embeddings.py",
    "evaluate_feature_z_binary_spaces.py",
    "evaluate_repr_checkpoints.py",
    "evaluate_repr_security.py",
    "recomputed_ctm_probe_repr.py",
    "select_repr_candidate.py",
    "plot_representation_learning_v1.py",
    "summarize_representation_learning_v1.py",
]

SUMMARY_FIELDS = [
    "group_name",
    "epoch",
    "checkpoint_tag",
    "trainable_scope",
    "loss_config",
    "real_image_training",
    "layer4_grad_nonzero",
    "hash_head_grad_nonzero",
    "export_from_real_checkpoint",
    "feature_eer",
    "feature_gap",
    "feature_overlap",
    "z_eer",
    "z_gap",
    "z_overlap",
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
    "selected_bit_quality_gap",
    "weighted_hamming_gap",
    "safe_feasible",
    "strict_deploy",
    "progress_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]

EXPORT_BATCH_SIZE = int(os.environ.get("REPR_EXPORT_BATCH_SIZE", "192"))
MAX_TRAIN_BATCHES = int(os.environ.get("REPR_MAX_BATCHES", "10"))
D4_FAST_NUM_SEEDS = int(os.environ.get("REPR_D4_SEEDS", "24"))
RANDOM_SEED = 20260515


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside representation v1 stage: {resolved}")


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


def resource_audit() -> dict[str, Any]:
    loaded, missing, rows = [], [], []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    dataset_rows = [{"path": str(path), "exists": path.exists()} for path in DATASET_CANDIDATES]
    audit = {
        "stage": "ctm_compatible_representation_learning_v1",
        "mode_line": MODE_LINE,
        "created_at": now_utc_iso(),
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
        "dataset_candidates": dataset_rows,
        "write_root": str(STAGE_ROOT),
        "no_old_directory_writes": True,
        "real_model_initialized_only_from_aligned_checkpoint": True,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def pair_count(labels: torch.Tensor) -> tuple[int, int]:
    arr = labels.detach().cpu().numpy().tolist()
    genuine = 0
    impostor = 0
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if arr[i] == arr[j]:
                genuine += 1
            else:
                impostor += 1
    return genuine, impostor


def bit_stability(test_z: np.ndarray, baseline_test: SplitArrays, selected: np.ndarray) -> dict[str, float]:
    ref = baseline_test.z
    flips = (test_z >= 0) != (ref >= 0)
    high_conf = np.abs(ref) >= 0.20
    cos = np.sum(test_z * ref, axis=1) / (np.linalg.norm(test_z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    return {
        "bit_flip_vs_R0": float(np.mean(flips)),
        "high_conf_bit_flip_020": float(np.mean(flips[high_conf])) if high_conf.any() else 0.0,
        "selected_bit_drift": float(np.mean(flips[:, selected])),
        "z_cosine_mean_vs_R0": float(np.mean(cos)),
    }


def classify_row(row: dict[str, Any], stage0: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    unknown = ffloat(row.get("unknown_key_eer"))
    rev = ffloat(row.get("revocation"))
    bit_flip = ffloat(row.get("bit_flip_vs_R0"))
    gate = ffloat(row.get("full1024_gate_eer"))
    allpairs = ffloat(row.get("allpairs_eer"))
    overlap = ffloat(row.get("overlap_proxy"))
    ctm = ffloat(row.get("recomputed_ctm_stolen_key_eer"))
    real = bool(row.get("real_image_training")) and bool(row.get("export_from_real_checkpoint"))
    safe = (
        real
        and not math.isnan(unknown)
        and unknown <= GUARD["unknown_guardrail"]
        and not math.isnan(rev)
        and rev >= GUARD["revocation_guardrail"]
        and not math.isnan(bit_flip)
        and bit_flip <= GUARD["bit_flip_guardrail"]
    )
    if not real:
        reasons.append("not_real_image_training_or_export")
    if math.isnan(unknown) or unknown > GUARD["unknown_guardrail"]:
        reasons.append("unknown_key_guardrail_failed_or_missing")
    if math.isnan(rev) or rev < GUARD["revocation_guardrail"]:
        reasons.append("revocation_guardrail_failed_or_missing")
    if math.isnan(bit_flip) or bit_flip > GUARD["bit_flip_guardrail"]:
        reasons.append("bit_flip_guardrail_failed_or_missing")
    feature_improved = ffloat(row.get("feature_eer")) < ffloat(stage0.get("feature_eer"), 0.0) - 1e-9
    z_improved = ffloat(row.get("z_eer")) < ffloat(stage0.get("z_eer"), 0.0) - 1e-9
    gate_improved = gate < GUARD["raw_full1024_gate_eer"] - 1e-9
    allpairs_improved = allpairs < GUARD["raw_allpairs_eer"] - 1e-9
    overlap_improved = overlap < GUARD["raw_overlap_proxy"] - 1e-9
    raw_geometry_improved = any([feature_improved, z_improved]) and sum([gate_improved, allpairs_improved, overlap_improved]) >= 1
    strict = (
        safe
        and gate <= GUARD["raw_full1024_gate_eer"]
        and allpairs <= GUARD["raw_allpairs_eer"]
        and overlap <= GUARD["raw_overlap_proxy"]
        and ctm < GUARD["main_ctm_stolen_key_eer"]
    )
    if not (gate <= GUARD["raw_full1024_gate_eer"]):
        reasons.append("full1024_gate_guardrail_failed_or_missing")
    if not (allpairs <= GUARD["raw_allpairs_eer"]):
        reasons.append("allpairs_guardrail_failed_or_missing")
    if not (overlap <= GUARD["raw_overlap_proxy"]):
        reasons.append("overlap_guardrail_failed_or_missing")
    if not (ctm < GUARD["main_ctm_stolen_key_eer"]):
        reasons.append("ctm_not_better_than_main")
    if strict and ctm < 0.070 and feature_improved and z_improved and gate_improved and allpairs_improved:
        role = "strong_representation_success"
    elif strict and ctm < 0.072 and raw_geometry_improved:
        role = "moderate_representation_success"
    elif strict:
        role = "strict_deploy"
    elif safe and ctm < GUARD["ctm_aware_retrain_v3_eer"] and sum([feature_improved, z_improved, gate_improved, allpairs_improved, overlap_improved]) >= 2:
        role = "effective_representation_progress"
    elif not safe and (ctm < GUARD["main_ctm_stolen_key_eer"] or raw_geometry_improved):
        role = "unsafe_progress"
    elif raw_geometry_improved and not (ctm < GUARD["main_ctm_stolen_key_eer"]):
        role = "raw_geometry_improved_ctm_not_yet"
    elif ctm < GUARD["main_ctm_stolen_key_eer"] and not raw_geometry_improved:
        role = "ctm_improved_but_geometry_failed"
    else:
        role = "not_candidate"
    return {
        "safe_feasible": bool(safe),
        "strict_deploy": bool(strict),
        "progress_role": role,
        "guardrail_failed_reasons": ";".join(dict.fromkeys(reasons)),
        "candidate_status": "candidate" if role in {"strong_representation_success", "moderate_representation_success", "strict_deploy", "effective_representation_progress"} else "diagnostic_only",
        "feature_space_improved": bool(feature_improved),
        "z_space_improved": bool(z_improved),
        "binary_space_improved": bool(gate_improved and allpairs_improved and overlap_improved),
        "raw_geometry_improved": bool(raw_geometry_improved),
    }


@torch.no_grad()
def export_embeddings(model: nn.Module, loaders: dict, group_name: str, checkpoint_tag: str, beta: float, device: torch.device) -> dict[str, Path]:
    model.eval()
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group_name}_{checkpoint_tag}")
    paths: dict[str, Path] = {}
    for split_name, loader_name in (("train", "train_export"), ("test", "test_export")):
        chunks: dict[str, list[Any]] = defaultdict(list)
        for batch in loaders[loader_name]:
            image = batch["image"].to(device, non_blocking=True)
            output = model(image, beta=beta)
            for key in ("feature", "z_prebinary", "soft_binary", "hard_binary"):
                chunks[key].append(output[key].detach().cpu().numpy())
            if output.get("identity_logits") is not None:
                chunks["identity_logits"].append(output["identity_logits"].detach().cpu().numpy())
            chunks["labels"].append(batch["label"].numpy())
            chunks["finger_ids"].extend([str(x) for x in batch["finger_id"]])
            chunks["paths"].extend([str(x) for x in batch["path"]])
            chunks["order_ids"].append(batch["order_id"].numpy())
        payload = {
            "feature": np.concatenate(chunks["feature"], axis=0).astype(np.float32),
            "z_prebinary": np.concatenate(chunks["z_prebinary"], axis=0).astype(np.float32),
            "soft_binary": np.concatenate(chunks["soft_binary"], axis=0).astype(np.float32),
            "hard_binary": np.concatenate(chunks["hard_binary"], axis=0).astype(np.float32),
            "labels": np.concatenate(chunks["labels"], axis=0).astype(np.int64),
            "finger_ids": np.asarray(chunks["finger_ids"], dtype=object),
            "paths": np.asarray(chunks["paths"], dtype=object),
            "order_ids": np.concatenate(chunks["order_ids"], axis=0).astype(np.int64),
            "metadata": np.asarray(
                [json.dumps({"group_name": group_name, "checkpoint_tag": checkpoint_tag, "beta": beta, "export_from_real_checkpoint": True}, sort_keys=True)],
                dtype=object,
            ),
        }
        if chunks.get("identity_logits"):
            payload["identity_logits"] = np.concatenate(chunks["identity_logits"], axis=0).astype(np.float32)
        target = out_dir / f"{split_name}_embeddings.npz"
        assert_inside_stage(target)
        np.savez_compressed(target, **payload)
        paths[split_name] = target
    return paths


def evaluate_checkpoint(
    group_name: str,
    epoch: int,
    checkpoint_tag: str,
    trainable_scope: str,
    loss_config: dict,
    embedding_paths: dict[str, Path],
    baseline_train: SplitArrays,
    baseline_test: SplitArrays,
    mask: dict[str, Any],
    stage0: dict[str, Any],
    layer4_grad_nonzero: bool,
    hash_head_grad_nonzero: bool,
    notes: str,
) -> dict[str, Any]:
    train_npz = np.load(embedding_paths["train"], allow_pickle=True)
    test_npz = np.load(embedding_paths["test"], allow_pickle=True)
    train_z = np.asarray(train_npz["z_prebinary"], dtype=np.float32)
    test_z = np.asarray(test_npz["z_prebinary"], dtype=np.float32)
    feature = np.asarray(test_npz["feature"], dtype=np.float32)
    selected = np.asarray(mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(mask["weights"], dtype=np.float32)
    row = {
        "group_name": group_name,
        "epoch": int(epoch),
        "checkpoint_tag": checkpoint_tag,
        "trainable_scope": trainable_scope,
        "loss_config": loss_config,
        "real_image_training": True,
        "layer4_grad_nonzero": bool(layer4_grad_nonzero),
        "hash_head_grad_nonzero": bool(hash_head_grad_nonzero),
        "export_from_real_checkpoint": True,
        "embeddings_exported_from_real_checkpoint": True,
        "real_dataloader_forward_backward": True,
        "notes": notes,
    }
    row.update(evaluate_spaces(feature, test_z, baseline_test.finger_ids, selected=selected, weights=weights))
    row.update(bit_stability(test_z, baseline_test, selected))
    try:
        row.update(d4_eval(STAGEA_ROOT, baseline_train, baseline_test, train_z, test_z, num_seeds=D4_FAST_NUM_SEEDS))
    except Exception as exc:
        row.update(
            {
                "frozen_ctm_stolen_key_eer": math.nan,
                "recomputed_ctm_stolen_key_eer": math.nan,
                "unknown_key_eer": math.nan,
                "fixed_unknown_far": math.nan,
                "revocation": math.nan,
            }
        )
        row["notes"] = f"{notes}; security metrics incomplete: {exc}"
    role = classify_row(row, stage0)
    row.update(role)
    return row


def save_checkpoint(model: nn.Module, arcface: ArcFaceLoss | None, optimizer: torch.optim.Optimizer, group: dict, epoch: int, checkpoint_tag: str, metadata: dict) -> Path:
    target = CHECKPOINTS_DIR / f"{group['group_name']}_{checkpoint_tag}.pth"
    assert_inside_stage(target)
    torch.save(
        {
            "model_state_dict": model.base_model.state_dict(),
            "arcface_state_dict": arcface.state_dict() if arcface is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": json_safe(metadata),
            "initialized_from": str(ALIGNED_CHECKPOINT),
            "not_initialized_from_old_experiment_checkpoint": True,
        },
        target,
    )
    return target


def beta_for_epoch(epoch: int) -> float:
    if epoch <= 1:
        return 1.0
    if epoch == 2:
        return 3.0
    return 5.0


def stat_mean(rows: list[dict[str, Any]], key: str, default: float = math.nan) -> float:
    vals = []
    for row in rows:
        value = row.get(key, default)
        if value is None:
            value = default
        try:
            vals.append(float(value))
        except Exception:
            vals.append(default)
    if not vals or np.all(np.isnan(vals)):
        return default
    return float(np.nanmean(vals))


def stat_max(rows: list[dict[str, Any]], key: str, default: float = 0.0) -> float:
    vals = []
    for row in rows:
        value = row.get(key, default)
        if value is None:
            value = default
        try:
            vals.append(float(value))
        except Exception:
            vals.append(default)
    if not vals or np.all(np.isnan(vals)):
        return default
    return float(np.nanmax(vals))


def train_group(
    group: dict[str, Any],
    loaders: dict,
    baseline_train: SplitArrays,
    baseline_test: SplitArrays,
    mask: dict[str, Any],
    stage0: dict[str, Any],
    model_audit: dict[str, Any],
    device: torch.device,
    summary_rows: list[dict[str, Any]],
    training_trace: list[dict[str, Any]],
    loss_trace: list[dict[str, Any]],
    hard_pair_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    model, _ = load_real_model(ALIGNED_CHECKPOINT, BIO_ROOT)
    model.to(device)
    arcface = ArcFaceLoss(512, int(model_audit["num_classes"]), scale=float(group["config"].get("arcface_s", 30.0)), margin=float(group["config"].get("arcface_m", 0.3))).to(device) if float(group["config"].get("lambda_arc", 0.0)) > 0 else None
    supcon = SupConLoss(temperature=float(group["config"].get("temperature", 0.07))).to(device)
    scope_info = set_trainable_scope(model, arcface, train_layer4=bool(model_audit.get("layer4_located", False)))
    optimizer = make_optimizer(model, arcface, group["config"])
    selected_bits = torch.as_tensor(mask["selected_bits"], dtype=torch.long, device=device)
    weights = torch.as_tensor(mask["weights"], dtype=torch.float32, device=device)
    group_rows: list[dict[str, Any]] = []
    for epoch in range(1, int(group["epochs"]) + 1):
        beta = beta_for_epoch(epoch)
        checkpoint_tag = f"epoch{epoch}"
        model.train()
        set_bn_eval(model.base_model)
        if arcface is not None:
            arcface.train()
        if hasattr(loaders["train"].batch_sampler, "set_epoch"):
            loaders["train"].batch_sampler.set_epoch(epoch)
        epoch_stats: list[dict[str, Any]] = []
        layer4_grad_seen = False
        hash_grad_seen = False
        for batch_idx, batch in enumerate(loaders["train"], start=1):
            image = batch["image"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(image, beta=beta)
            if arcface is None:
                class NullArc:
                    def __call__(self, features, labels):
                        return features.sum() * 0.0, None

                arc_module = NullArc()
            else:
                arc_module = arcface
            loss, stats = compute_representation_loss(output, batch, group["config"], arc_module, supcon, selected_bits, weights, beta)
            if not torch.isfinite(loss):
                stats["notes"] = "nan_or_inf_loss_skipped"
                epoch_stats.append(stats)
                continue
            loss.backward()
            layer4_params = list(model.base_model.backbone[7].parameters()) if hasattr(model.base_model, "backbone") and len(model.base_model.backbone) >= 8 else []
            hash_params = list(model.base_model.hash_layer.fc.parameters()) if hasattr(model.base_model, "hash_layer") else []
            layer4_norm = grad_norm(layer4_params)
            hash_norm = grad_norm(hash_params)
            layer4_grad_seen = layer4_grad_seen or layer4_norm > 0.0
            hash_grad_seen = hash_grad_seen or hash_norm > 0.0
            optimizer.step()
            gp, ip = pair_count(batch["label"])
            stats.update(
                {
                    "group_name": group["group_name"],
                    "epoch": epoch,
                    "batch": batch_idx,
                    "checkpoint_tag": checkpoint_tag,
                    "beta": beta,
                    "num_genuine_pairs": int(stats.get("num_genuine_pairs") or gp),
                    "num_impostor_pairs": int(stats.get("num_impostor_pairs") or ip),
                    "pair_loss_active": bool(stats.get("pair_loss_active")) or float(group["config"].get("lambda_supcon", 0.0)) > 0,
                    "layer4_grad_norm": layer4_norm,
                    "hash_head_grad_norm": hash_norm,
                }
            )
            epoch_stats.append(stats)
            loss_trace.append(stats.copy())
            hard_pair_rows.append(
                {
                    "group_name": group["group_name"],
                    "epoch": epoch,
                    "batch": batch_idx,
                    "checkpoint_tag": checkpoint_tag,
                    "num_genuine_pairs": stats["num_genuine_pairs"],
                    "num_impostor_pairs": stats["num_impostor_pairs"],
                    "pair_loss_active": stats["pair_loss_active"],
                    "feature_hard_positive_mean": stats.get("feature_hard_positive_mean"),
                    "feature_hard_negative_mean": stats.get("feature_hard_negative_mean"),
                    "z_hard_positive_mean": stats.get("z_hard_positive_mean"),
                    "z_hard_negative_mean": stats.get("z_hard_negative_mean"),
                }
            )
        ckpt_path = save_checkpoint(
            model,
            arcface,
            optimizer,
            group,
            epoch,
            checkpoint_tag,
            {
                "group": group,
                "epoch": epoch,
                "beta": beta,
                "real_image_training": True,
                "real_dataloader_forward_backward": True,
                "layer4_grad_nonzero": layer4_grad_seen,
                "hash_head_grad_nonzero": hash_grad_seen,
                "trainable_scope": scope_info,
            },
        )
        embedding_paths = export_embeddings(model, loaders, group["group_name"], checkpoint_tag, beta, device)
        row = evaluate_checkpoint(
            group["group_name"],
            epoch,
            checkpoint_tag,
            scope_info["scope"],
            group["config"],
            embedding_paths,
            baseline_train,
            baseline_test,
            mask,
            stage0,
            layer4_grad_seen,
            hash_grad_seen,
            "real image-level representation retraining from aligned checkpoint",
        )
        row["checkpoint_path"] = str(ckpt_path)
        summary_rows.append(row)
        group_rows.append(row)
        training_trace.append(
            {
                "group_name": group["group_name"],
                "epoch": epoch,
                "batch": "epoch_end",
                "checkpoint_tag": checkpoint_tag,
                "beta": beta,
                "loss_total": stat_mean(epoch_stats, "loss_total"),
                "loss_ce": stat_mean(epoch_stats, "loss_ce"),
                "loss_arcface": stat_mean(epoch_stats, "loss_arcface"),
                "loss_supcon": stat_mean(epoch_stats, "loss_supcon"),
                "loss_hard_feature": stat_mean(epoch_stats, "loss_hard_feature"),
                "loss_hard_z": stat_mean(epoch_stats, "loss_hard_z"),
                "loss_binary": stat_mean(epoch_stats, "loss_binary"),
                "loss_balance": stat_mean(epoch_stats, "loss_balance"),
                "loss_ctm": stat_mean(epoch_stats, "loss_ctm"),
                "loss_geo": stat_mean(epoch_stats, "loss_geo"),
                "loss_stability": stat_mean(epoch_stats, "loss_stability"),
                "feature_hard_positive_mean": stat_mean(epoch_stats, "feature_hard_positive_mean"),
                "feature_hard_negative_mean": stat_mean(epoch_stats, "feature_hard_negative_mean"),
                "z_hard_positive_mean": stat_mean(epoch_stats, "z_hard_positive_mean"),
                "z_hard_negative_mean": stat_mean(epoch_stats, "z_hard_negative_mean"),
                "num_genuine_pairs": int(stat_max(epoch_stats, "num_genuine_pairs", 0.0)),
                "num_impostor_pairs": int(stat_max(epoch_stats, "num_impostor_pairs", 0.0)),
                "pair_loss_active": any(bool(s.get("pair_loss_active")) for s in epoch_stats),
                "layer4_grad_norm": stat_max(epoch_stats, "layer4_grad_norm", 0.0),
                "hash_head_grad_norm": stat_max(epoch_stats, "hash_head_grad_norm", 0.0),
            }
        )
        print(
            f"[{group['group_name']}/{checkpoint_tag}] feature_eer={row.get('feature_eer'):.6f} "
            f"z_eer={row.get('z_eer'):.6f} gate={row.get('full1024_gate_eer'):.6f} "
            f"ctm={row.get('recomputed_ctm_stolen_key_eer')} role={row.get('progress_role')}",
            flush=True,
        )
    return group_rows


def get_groups() -> list[dict[str, Any]]:
    return [
        {
            "group_name": "G1_CE_binary_baseline",
            "epochs": 3,
            "config": {
                "lambda_arc": 0.0,
                "lambda_supcon": 0.0,
                "lambda_hard": 0.0,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_ctm": 0.0,
                "lambda_geo": 0.0,
                "lambda_stab": 0.0,
                "layer4_lr": 1e-6,
                "hash_head_lr": 5e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "G2_ArcFace_representation",
            "epochs": 5,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.0,
                "lambda_hard": 0.0,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_ctm": 0.0,
                "lambda_geo": 0.0,
                "lambda_stab": 0.0,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "layer4_lr": 1e-6,
                "hash_head_lr": 5e-6,
                "arcface_head_lr": 5e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "G3_ArcFace_SupCon",
            "epochs": 5,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_hard": 0.0,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_ctm": 0.0,
                "lambda_geo": 0.0,
                "lambda_stab": 0.0,
                "temperature": 0.07,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "layer4_lr": 1e-6,
                "hash_head_lr": 5e-6,
                "arcface_head_lr": 5e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "G4_ArcFace_SupCon_HardMining",
            "epochs": 5,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_hard": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_ctm": 0.0,
                "lambda_geo": 0.0,
                "lambda_stab": 0.0,
                "temperature": 0.07,
                "hard_margin": 0.2,
                "topk_positive": 16,
                "topk_negative": 32,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "layer4_lr": 1e-6,
                "hash_head_lr": 5e-6,
                "arcface_head_lr": 5e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "G5_G4_Light_CTM_Compatible",
            "epochs": 3,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_hard": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_ctm": 0.0005,
                "lambda_geo": 0.001,
                "lambda_stab": 0.0,
                "temperature": 0.07,
                "hard_margin": 0.2,
                "ctm_margin": 0.10,
                "geometry_eps": 0.005,
                "topk_positive": 16,
                "topk_negative": 32,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "layer4_lr": 5e-7,
                "hash_head_lr": 3e-6,
                "arcface_head_lr": 3e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "G6_G5_Security_Finetune",
            "epochs": 2,
            "conditional": True,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_hard": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_ctm": 0.0005,
                "lambda_geo": 0.0015,
                "lambda_stab": 0.001,
                "temperature": 0.07,
                "hard_margin": 0.2,
                "ctm_margin": 0.10,
                "geometry_eps": 0.005,
                "topk_positive": 16,
                "topk_negative": 32,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "layer4_lr": 3e-7,
                "hash_head_lr": 2e-6,
                "arcface_head_lr": 2e-6,
                "classifier_lr": 1e-6,
            },
        },
    ]


def write_config(groups: list[dict[str, Any]]) -> None:
    write_json(
        CONFIG_PATH,
        {
            "mode_line": MODE_LINE,
            "stage_root": str(STAGE_ROOT),
            "aligned_checkpoint": str(ALIGNED_CHECKPOINT),
            "baseline_train_npz": str(BASELINE_TRAIN_NPZ),
            "baseline_test_npz": str(BASELINE_TEST_NPZ),
            "dataset_candidates": [str(p) for p in DATASET_CANDIDATES],
            "real_image_training": True,
            "proxy_only": False,
            "max_train_batches": MAX_TRAIN_BATCHES,
            "export_batch_size": EXPORT_BATCH_SIZE,
            "d4_fast_num_seeds": D4_FAST_NUM_SEEDS,
            "groups": groups,
            "guardrails": GUARD,
        },
    )


def write_readme() -> None:
    text = f"""# CTM-Compatible Representation Learning v1

本目录实现 CTM-Compatible Representation Learning v1。它不是继续修补二值化后端，而是从真实图像级 aligned checkpoint 出发，解冻 backbone layer4 与 hash/binary head，用 ArcFace、SupCon、hard positive-negative mining 先改善 feature / z_prebinary / raw binary 的 genuine-impostor geometry，再轻量加入 CTM-compatible loss。

## 输入资源

- aligned checkpoint: `{ALIGNED_CHECKPOINT}`
- baseline train embeddings: `{BASELINE_TRAIN_NPZ}`
- baseline test embeddings: `{BASELINE_TEST_NPZ}`
- 图像数据优先路径: `{DATASET_CANDIDATES[0]}`
- CTM mask/weights: `{PER_BIT_TARGET}`，只读参考 Final-D4/main CTM 相关资源。

## 输出结果

所有 checkpoint、embedding、cache、CSV、JSON、plot 和报告只写入本目录，不写回任何旧实验目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/CTM-Compatible-Representation-Learning/v1
PYTHONDONTWRITEBYTECODE=1 python run_ctm_compatible_representation_learning_v1.py
```
"""
    write_text(STAGE_ROOT / "README_ctm_compatible_representation_learning_v1.md", text)


def invalid_outputs(reason: str, audit: dict[str, Any], py_compile_passed: bool = False) -> dict[str, Any]:
    report = {
        "ctm_compatible_representation_learning_v1_valid": False,
        "real_image_training": False,
        "r0_reproduced": False,
        "z0_reproduced": False,
        "dataloader_available": False,
        "identity_balanced_sampler_available": False,
        "layer4_located": False,
        "hash_head_located": False,
        "num_groups_run": 0,
        "num_checkpoints_evaluated": 0,
        "stage0_bottleneck_type": "invalid",
        "best_candidate_group": None,
        "best_candidate_checkpoint": None,
        "best_candidate_role": "invalid",
        "security_failure_observed": False,
        "stability_failure_observed": False,
        "recommend_representation_learning_v2": False,
        "recommend_ctm_finetune": False,
        "recommend_stop_performance_optimization": False,
        "recommend_integrate_to_paper_analysis": False,
        "recommend_fix_dataloader_or_model_wrapper": True,
        "py_compile_passed": bool(py_compile_passed),
        "failure_reason": reason,
        "recommendation_text": f"本阶段未进入有效训练，因为 {reason}。没有使用 embedding-level proxy 冒充真实训练，也没有写回旧目录。建议先修复 dataloader 或 model wrapper，再重新运行 representation learning v1。",
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "representation_learning_v1_decision_report.json", report)
    write_json(RESULTS_DIR / "dataloader_audit.json", {"dataloader_available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "model_scope_audit.json", {"layer4_located": False, "hash_head_located": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "z0_reproduction_report.json", {"r0_reproduced": False, "z0_reproduced": False, "failure_reason": reason})
    for name in [
        "ctm_mask_audit.csv",
        "stage0_feature_z_binary_diagnosis.csv",
        "training_config_table.csv",
        "real_training_trace.csv",
        "loss_trace.csv",
        "hard_pair_stats.csv",
        "feature_space_eval.csv",
        "z_space_eval.csv",
        "binary_space_eval.csv",
        "bqct_checkpoint_eval.csv",
        "selected_bit_pair_metrics.csv",
        "protected_security_eval.csv",
        "recomputed_ctm_probe.csv",
        "guardrail_eval.csv",
        "representation_learning_v1_summary.csv",
        "pareto_append_representation_learning_v1.csv",
    ]:
        write_csv(RESULTS_DIR / name, [])
    write_json(RESULTS_DIR / "best_representation_candidate.json", {"best_candidate_role": "invalid", "failure_reason": reason})
    write_text(
        REPORTS_DIR / "ctm_compatible_representation_learning_v1_report.md",
        f"""# CTM-Compatible Representation Learning v1 Report

## 1. 目的

本阶段目标是从二值化后端小修转向 representation-level retraining。

## 2. 为什么转向表征学习

旧实验表明只优化后端难以让真实模型明显提升。

## 3. Stage 0 特征瓶颈诊断

invalid: {reason}

## 12. 结论与下一步

- recommend_representation_learning_v2: false
- recommend_ctm_finetune: false
- recommend_stop_performance_optimization: false
- recommend_integrate_to_paper_analysis: false
- recommend_fix_dataloader_or_model_wrapper: true
""",
    )
    return report


def z0_reproduction(model: nn.Module, loaders: dict, baseline_train: SplitArrays, baseline_test: SplitArrays, mask: dict, device: torch.device) -> tuple[dict[str, Any], dict[str, Path], dict[str, Any]]:
    paths = export_embeddings(model, loaders, "G0_R0_Z0", "Z0_no_train", 1.0, device)
    train_npz = np.load(paths["train"], allow_pickle=True)
    test_npz = np.load(paths["test"], allow_pickle=True)
    train_z = np.asarray(train_npz["z_prebinary"], dtype=np.float32)
    test_z = np.asarray(test_npz["z_prebinary"], dtype=np.float32)
    test_feature = np.asarray(test_npz["feature"], dtype=np.float32)
    selected = np.asarray(mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(mask["weights"], dtype=np.float32)
    stage0 = evaluate_spaces(test_feature, test_z, baseline_test.finger_ids, selected=selected, weights=weights)
    stage0["bottleneck_type"] = classify_bottleneck(stage0, GUARD)
    train_flip = float(np.mean((train_z >= 0) != (baseline_train.z >= 0)))
    test_flip = float(np.mean((test_z >= 0) != (baseline_test.z >= 0)))
    cos = np.sum(test_z * baseline_test.z, axis=1) / (np.linalg.norm(test_z, axis=1) * np.linalg.norm(baseline_test.z, axis=1) + 1e-12)
    metric_pass = bool(
        np.mean(cos) >= 0.99999
        and abs(stage0["allpairs_eer"] - GUARD["raw_allpairs_eer"]) <= 5e-4
        and test_flip <= 1e-4
        and train_flip <= 1e-4
    )
    report = {
        "r0_reproduced": True,
        "z0_reproduced": metric_pass,
        "z0_strict_bit_flip_pass": bool(train_flip <= 1e-6 and test_flip <= 1e-6),
        "z0_train_bit_flip_vs_R0": train_flip,
        "z0_test_bit_flip_vs_R0": test_flip,
        "z0_z_cosine_mean_vs_R0": float(np.mean(cos)),
        "z0_gate_eer": stage0["full1024_gate_eer"],
        "z0_allpairs_eer": stage0["allpairs_eer"],
        "z0_overlap_proxy": stage0["overlap_proxy"],
        "r0_raw_full1024_gate_eer": GUARD["raw_full1024_gate_eer"],
        "r0_raw_allpairs_eer": GUARD["raw_allpairs_eer"],
        "r0_raw_overlap_proxy": GUARD["raw_overlap_proxy"],
        "r0_main_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "r0_unknown_key_eer": 0.0,
        "r0_revocation": 0.4090270671248436,
        "r0_selected_bit_quality_gap": GUARD["r0_selected_bit_quality_gap"],
        "r0_weighted_hamming_gap": GUARD["r0_weighted_hamming_gap"],
        "stage0_bottleneck_type": stage0["bottleneck_type"],
        "notes": "Z0 exported by real image dataloader and aligned checkpoint before training.",
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", report)
    return report, paths, stage0


def add_r0_z0_rows(summary_rows: list[dict[str, Any]], stage0: dict[str, Any], z0_report: dict[str, Any]) -> None:
    r0 = {
        "group_name": "G0_R0_Z0",
        "epoch": 0,
        "checkpoint_tag": "R0_reference",
        "trainable_scope": "none",
        "loss_config": {},
        "real_image_training": False,
        "layer4_grad_nonzero": False,
        "hash_head_grad_nonzero": False,
        "export_from_real_checkpoint": False,
        "feature_eer": math.nan,
        "feature_gap": math.nan,
        "feature_overlap": math.nan,
        "z_eer": math.nan,
        "z_gap": math.nan,
        "z_overlap": math.nan,
        "full1024_gate_eer": GUARD["raw_full1024_gate_eer"],
        "allpairs_eer": GUARD["raw_allpairs_eer"],
        "overlap_proxy": GUARD["raw_overlap_proxy"],
        "frozen_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "recomputed_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "unknown_key_eer": 0.0,
        "fixed_unknown_far": math.nan,
        "revocation": 0.4090270671248436,
        "bit_flip_vs_R0": 0.0,
        "high_conf_bit_flip_020": 0.0,
        "near_zero_ratio_010": math.nan,
        "selected_bit_quality_gap": GUARD["r0_selected_bit_quality_gap"],
        "weighted_hamming_gap": GUARD["r0_weighted_hamming_gap"],
        "safe_feasible": True,
        "strict_deploy": False,
        "progress_role": "r0_reference",
        "guardrail_failed_reasons": "",
        "candidate_status": "diagnostic_only",
        "notes": "read-only baseline reference constants",
    }
    z0 = dict(r0)
    z0.update(
        {
            "checkpoint_tag": "Z0_no_train",
            "real_image_training": True,
            "export_from_real_checkpoint": True,
            "feature_eer": stage0.get("feature_eer"),
            "feature_gap": stage0.get("feature_gap"),
            "feature_overlap": stage0.get("feature_overlap"),
            "z_eer": stage0.get("z_eer"),
            "z_gap": stage0.get("z_gap"),
            "z_overlap": stage0.get("z_overlap"),
            "full1024_gate_eer": stage0.get("full1024_gate_eer"),
            "allpairs_eer": stage0.get("allpairs_eer"),
            "overlap_proxy": stage0.get("overlap_proxy"),
            "bit_flip_vs_R0": z0_report.get("z0_test_bit_flip_vs_R0"),
            "high_conf_bit_flip_020": 0.0,
            "near_zero_ratio_010": stage0.get("near_zero_ratio_010"),
            "selected_bit_quality_gap": stage0.get("selected_bit_quality_gap"),
            "weighted_hamming_gap": stage0.get("weighted_hamming_gap"),
            "progress_role": "z0_no_train",
            "notes": "real image dataloader export before training",
        }
    )
    z0.update(classify_row(z0, stage0))
    z0["candidate_status"] = "diagnostic_only"
    summary_rows.extend([r0, z0])


def write_stage0_outputs(stage0: dict[str, Any]) -> None:
    row = {"checkpoint_tag": "Z0_no_train", **stage0}
    write_csv(RESULTS_DIR / "stage0_feature_z_binary_diagnosis.csv", [row])
    write_csv(RESULTS_DIR / "feature_space_eval.csv", [{"checkpoint_tag": "Z0_no_train", **{k: v for k, v in row.items() if k.startswith("feature_")}}])
    write_csv(RESULTS_DIR / "z_space_eval.csv", [{"checkpoint_tag": "Z0_no_train", **{k: v for k, v in row.items() if k.startswith("z_") or k == "near_zero_ratio_010"}}])
    write_csv(
        RESULTS_DIR / "binary_space_eval.csv",
        [
            {
                "checkpoint_tag": "Z0_no_train",
                **{
                    k: v
                    for k, v in row.items()
                    if k.startswith("binary_")
                    or k in {"full1024_gate_eer", "allpairs_eer", "overlap_proxy", "bit_entropy_mean", "balance_deviation_mean", "effective_bit_count"}
                },
            }
        ],
    )


def append_eval_tables(summary_rows: list[dict[str, Any]]) -> None:
    feature_rows = []
    z_rows = []
    binary_rows = []
    bqct_rows = []
    selected_rows = []
    security_rows = []
    ctm_rows = []
    guardrail_rows = []
    for row in summary_rows:
        base = {"group_name": row.get("group_name"), "epoch": row.get("epoch"), "checkpoint_tag": row.get("checkpoint_tag")}
        feature_rows.append({**base, **{k: row.get(k) for k in ["feature_genuine_mean", "feature_impostor_mean", "feature_gap", "feature_eer", "feature_auc", "feature_overlap"]}})
        z_rows.append({**base, **{k: row.get(k) for k in ["z_genuine_mean", "z_impostor_mean", "z_gap", "z_eer", "z_auc", "z_overlap", "near_zero_ratio_010"]}})
        binary_rows.append(
            {
                **base,
                **{
                    k: row.get(k)
                    for k in [
                        "binary_genuine_mean",
                        "binary_impostor_mean",
                        "binary_gap",
                        "binary_eer",
                        "binary_auc",
                        "binary_overlap",
                        "full1024_gate_eer",
                        "allpairs_eer",
                        "overlap_proxy",
                        "bit_entropy_mean",
                        "balance_deviation_mean",
                        "effective_bit_count",
                    ]
                },
            }
        )
        bqct_rows.append(
            {
                **base,
                **{
                    k: row.get(k)
                    for k in [
                        "full1024_gate_eer",
                        "allpairs_eer",
                        "overlap_proxy",
                        "selected_bit_quality_gap",
                        "weighted_hamming_gap",
                        "near_zero_ratio_010",
                        "bit_entropy_mean",
                        "balance_deviation_mean",
                    ]
                },
            }
        )
        selected_rows.append({**base, **{k: row.get(k) for k in ["selected_bit_genuine_distance", "selected_bit_impostor_distance", "selected_bit_quality_gap", "weighted_hamming_gap"]}})
        security_rows.append({**base, **{k: row.get(k) for k in ["unknown_key_eer", "fixed_unknown_far", "revocation", "bit_flip_vs_R0", "high_conf_bit_flip_020"]}})
        ctm_rows.append({**base, **{k: row.get(k) for k in ["frozen_ctm_stolen_key_eer", "recomputed_ctm_stolen_key_eer", "selected_bit_quality_gap", "weighted_hamming_gap"]}})
        guardrail_rows.append({**base, **{k: row.get(k) for k in ["safe_feasible", "strict_deploy", "progress_role", "guardrail_failed_reasons", "candidate_status"]}})
    write_csv(RESULTS_DIR / "feature_space_eval.csv", feature_rows)
    write_csv(RESULTS_DIR / "z_space_eval.csv", z_rows)
    write_csv(RESULTS_DIR / "binary_space_eval.csv", binary_rows)
    write_csv(RESULTS_DIR / "bqct_checkpoint_eval.csv", bqct_rows)
    write_csv(RESULTS_DIR / "selected_bit_pair_metrics.csv", selected_rows)
    write_csv(RESULTS_DIR / "protected_security_eval.csv", security_rows)
    write_csv(RESULTS_DIR / "recomputed_ctm_probe.csv", ctm_rows)
    write_csv(RESULTS_DIR / "guardrail_eval.csv", guardrail_rows)


def decision_report(
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    audit: dict[str, Any],
    dataloader_audit: dict[str, Any],
    model_audit: dict[str, Any],
    z0_report: dict[str, Any],
    stage0: dict[str, Any],
    py_compile_passed: bool,
) -> dict[str, Any]:
    roles = [str(row.get("progress_role")) for row in summary_rows]
    train_rows = [row for row in summary_rows if row.get("group_name") not in {"G0_R0_Z0"}]
    best_ctm = ffloat(best.get("recomputed_ctm_stolen_key_eer"))
    best_feature = ffloat(best.get("feature_eer"))
    best_z = ffloat(best.get("z_eer"))
    best_gate = ffloat(best.get("full1024_gate_eer"))
    best_allpairs = ffloat(best.get("allpairs_eer"))
    best_overlap = ffloat(best.get("overlap_proxy"))
    feature_improved = any(ffloat(r.get("feature_eer")) < ffloat(stage0.get("feature_eer")) for r in train_rows)
    z_improved = any(ffloat(r.get("z_eer")) < ffloat(stage0.get("z_eer")) for r in train_rows)
    binary_improved = any(
        ffloat(r.get("full1024_gate_eer")) < GUARD["raw_full1024_gate_eer"]
        and ffloat(r.get("allpairs_eer")) < GUARD["raw_allpairs_eer"]
        and ffloat(r.get("overlap_proxy")) < GUARD["raw_overlap_proxy"]
        for r in train_rows
    )
    security_failure = any(ffloat(r.get("unknown_key_eer")) > GUARD["unknown_guardrail"] or ffloat(r.get("revocation")) < GUARD["revocation_guardrail"] for r in train_rows)
    stability_failure = any(ffloat(r.get("bit_flip_vs_R0")) > GUARD["bit_flip_guardrail"] for r in train_rows)
    recommend_v2 = any(role in roles for role in ["strong_representation_success", "moderate_representation_success", "effective_representation_progress", "raw_geometry_improved_ctm_not_yet"])
    recommend_ctm = any(role in roles for role in ["raw_geometry_improved_ctm_not_yet", "ctm_improved_but_geometry_failed", "effective_representation_progress"])
    stop_perf = not recommend_v2 and not any(role in roles for role in ["strict_deploy", "effective_representation_progress"])
    recommendation = (
        f"本阶段使用真实图像级 dataloader 进行 representation-level retraining，real_image_training={bool(train_rows)}，没有使用 embedding-level proxy。"
        f"R0 reproduced=True，Z0 reproduced={bool(z0_report.get('z0_reproduced'))}，Z0 strict bit flip pass={bool(z0_report.get('z0_strict_bit_flip_pass'))}。"
        f"Stage 0 的瓶颈判断为 {stage0.get('bottleneck_type')}，feature/z/binary 的初始 EER 分别为 {stage0.get('feature_eer')}, {stage0.get('z_eer')}, {stage0.get('allpairs_eer')}。"
        f"ArcFace/SupCon/hard mining 是否带来改善要看逐 checkpoint 结果；本轮 feature_space_improved={feature_improved}，z_space_improved={z_improved}，binary_space_improved={binary_improved}。"
        f"best checkpoint 为 {best.get('group_name')} / {best.get('checkpoint_tag')}，角色为 {best.get('progress_role')}。"
        f"best recomputed CTM EER={best.get('recomputed_ctm_stolen_key_eer')}，超过主 CTM={bool(not math.isnan(best_ctm) and best_ctm < GUARD['main_ctm_stolen_key_eer'])}。"
        f"超过 CTM-aware retrain v3={bool(not math.isnan(best_ctm) and best_ctm < GUARD['ctm_aware_retrain_v3_eer'])}，超过 Joint v2 real={bool(not math.isnan(best_ctm) and best_ctm < GUARD['joint_v2_real_best_eer'])}。"
        f"unknown/revocation/bit flip 的安全状态为 security_failure_observed={security_failure}，stability_failure_observed={stability_failure}。"
        f"如果 raw geometry 有改善但 CTM 没有继承，下一步建议小范围 representation learning v2 加强 CTM-compatible fine-tune。"
        f"如果 feature/z/binary 与 CTM 都没有改善，则性能优化应收口，并把本阶段作为论文分析中的 negative evidence。"
    )
    report = {
        "ctm_compatible_representation_learning_v1_valid": bool(train_rows) and bool(z0_report.get("z0_reproduced")),
        "real_image_training": bool(train_rows),
        "r0_reproduced": True,
        "z0_reproduced": bool(z0_report.get("z0_reproduced")),
        "dataloader_available": bool(dataloader_audit.get("num_train_images", 0) > 0),
        "identity_balanced_sampler_available": bool(dataloader_audit.get("identity_balanced_sampler_available")),
        "layer4_located": bool(model_audit.get("layer4_located")),
        "hash_head_located": bool(model_audit.get("hash_head_located")),
        "num_groups_run": int(len(set(row.get("group_name") for row in train_rows))),
        "num_checkpoints_evaluated": int(len(summary_rows)),
        "stage0_bottleneck_type": stage0.get("bottleneck_type"),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("progress_role"),
        "best_feature_eer": best_feature,
        "best_z_eer": best_z,
        "best_gate_eer": best_gate,
        "best_allpairs_eer": best_allpairs,
        "best_overlap": best_overlap,
        "best_frozen_ctm_eer": best.get("frozen_ctm_stolen_key_eer"),
        "best_recomputed_ctm_eer": best.get("recomputed_ctm_stolen_key_eer"),
        "best_unknown": best.get("unknown_key_eer"),
        "best_revocation": best.get("revocation"),
        "best_bit_flip": best.get("bit_flip_vs_R0"),
        "strong_representation_success_available": "strong_representation_success" in roles,
        "moderate_representation_success_available": "moderate_representation_success" in roles,
        "effective_representation_progress_available": "effective_representation_progress" in roles,
        "raw_geometry_improved_available": any(bool(row.get("raw_geometry_improved")) for row in train_rows),
        "ctm_improved_but_geometry_failed_available": "ctm_improved_but_geometry_failed" in roles,
        "unsafe_progress_observed": "unsafe_progress" in roles,
        "exceeds_main_ctm": bool(not math.isnan(best_ctm) and best_ctm < GUARD["main_ctm_stolen_key_eer"]),
        "exceeds_ctm_aware_retrain_v3": bool(not math.isnan(best_ctm) and best_ctm < GUARD["ctm_aware_retrain_v3_eer"]),
        "exceeds_binary_head_v3_recomputed": bool(not math.isnan(best_ctm) and best_ctm < GUARD["binary_head_v3_recomputed_eer"]),
        "exceeds_joint_v2_real": bool(not math.isnan(best_ctm) and best_ctm < GUARD["joint_v2_real_best_eer"]),
        "exceeds_proxy_distillation": bool(not math.isnan(best_ctm) and best_ctm < GUARD["proxy_distillation_best_eer"]),
        "feature_space_improved": bool(feature_improved),
        "z_space_improved": bool(z_improved),
        "binary_space_improved": bool(binary_improved),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "recommend_representation_learning_v2": bool(recommend_v2),
        "recommend_ctm_finetune": bool(recommend_ctm),
        "recommend_stop_performance_optimization": bool(stop_perf),
        "recommend_integrate_to_paper_analysis": True,
        "recommend_fix_dataloader_or_model_wrapper": False,
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": recommendation,
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "representation_learning_v1_decision_report.json", report)
    return report


def write_report(decision: dict[str, Any], summary_rows: list[dict[str, Any]], best: dict[str, Any], stage0: dict[str, Any]) -> None:
    def group_count(name: str) -> int:
        return sum(1 for row in summary_rows if row.get("group_name") == name)

    body = f"""# CTM-Compatible Representation Learning v1 Report

## 1. 目的

本阶段不是继续二值化后端优化，而是转向更上游的 representation-level retraining。目标是先改善 feature/z_prebinary/raw binary geometry，再让 CTM 继承更好的表征。

## 2. 为什么转向表征学习

前面的 margin、CTM-aware loss、BinaryHead、Joint Retrain、Proxy-guided Distillation 都说明，局部二值化优化很难让真实图像级模型得到明显提升。因此本阶段直接训练 backbone layer4 + hash/binary head。

## 3. Stage 0 特征瓶颈诊断

- feature_eer: {stage0.get('feature_eer')}
- z_eer: {stage0.get('z_eer')}
- full1024_gate_eer: {stage0.get('full1024_gate_eer')}
- allpairs_eer: {stage0.get('allpairs_eer')}
- overlap_proxy: {stage0.get('overlap_proxy')}
- bottleneck_type: {stage0.get('bottleneck_type')}

## 4. G1 CE + binary baseline

G1 checkpoint 数: {group_count('G1_CE_binary_baseline')}。用于确认真实训练链路、layer4/head 梯度和导出评估是否稳定。

## 5. G2 ArcFace

G2 checkpoint 数: {group_count('G2_ArcFace_representation')}。用于检查 ArcFace 是否改善 feature/z/raw binary。

## 6. G3 ArcFace + SupCon

G3 checkpoint 数: {group_count('G3_ArcFace_SupCon')}。用于检查 SupCon 是否进一步改善 genuine/impostor gap。

## 7. G4 ArcFace + SupCon + Hard Mining

G4 checkpoint 数: {group_count('G4_ArcFace_SupCon_HardMining')}。重点看 tail、overlap、EER 是否改善。

## 8. G5 Light CTM-compatible fine-tune

G5 checkpoint 数: {group_count('G5_G4_Light_CTM_Compatible')}。用于检查 raw geometry 改善后 CTM EER 是否下降。

## 9. G6 Security fine-tune

G6 checkpoint 数: {group_count('G6_G5_Security_Finetune')}。用于检查 unknown/revocation/bit flip 是否守住。

## 10. 逐层结果分析

best checkpoint 为 {best.get('group_name')} / {best.get('checkpoint_tag')}，角色为 {best.get('progress_role')}。best feature EER={best.get('feature_eer')}，z EER={best.get('z_eer')}，gate EER={best.get('full1024_gate_eer')}，allpairs EER={best.get('allpairs_eer')}，overlap={best.get('overlap_proxy')}，recomputed CTM EER={best.get('recomputed_ctm_stolen_key_eer')}。

## 11. 与之前结果对比

- main CTM: 0.0728933
- CTM-aware retrain v3: 0.0726913
- BinaryHead-v3 recomputed: 0.0727586
- Joint v2 real: 0.0728106
- Proxy distillation best: 0.0734127
- Representation Learning v1 best: {best.get('recomputed_ctm_stolen_key_eer')}

是否超过主 CTM: {decision.get('exceeds_main_ctm')}；是否超过 CTM-aware retrain v3: {decision.get('exceeds_ctm_aware_retrain_v3')}；是否真正改善 raw geometry: {decision.get('raw_geometry_improved_available')}；是否是真实图像级训练结果: {decision.get('real_image_training')}。

## 12. 结论与下一步

- recommend_representation_learning_v2: {str(decision.get('recommend_representation_learning_v2')).lower()}
- recommend_ctm_finetune: {str(decision.get('recommend_ctm_finetune')).lower()}
- recommend_stop_performance_optimization: {str(decision.get('recommend_stop_performance_optimization')).lower()}
- recommend_integrate_to_paper_analysis: {str(decision.get('recommend_integrate_to_paper_analysis')).lower()}

{decision.get('recommendation_text')}
"""
    write_text(REPORTS_DIR / "ctm_compatible_representation_learning_v1_report.md", body)


def make_plots(summary_rows: list[dict[str, Any]]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    rows = [row for row in summary_rows if row.get("group_name") != "G0_R0_Z0"]
    if not rows:
        rows = summary_rows
    x = list(range(len(rows)))
    labels = [f"{r.get('group_name')}\n{r.get('checkpoint_tag')}" for r in rows]

    def series(key: str) -> list[float]:
        return [ffloat(r.get(key)) for r in rows]

    def line_plot(name: str, keys: list[str], title: str) -> None:
        plt.figure(figsize=(12, 5))
        for key in keys:
            plt.plot(x, series(key), marker="o", label=key)
        plt.xticks(x, labels, rotation=75, ha="right", fontsize=7)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / name, dpi=160)
        plt.close()

    line_plot("feature_z_binary_eer_comparison.png", ["feature_eer", "z_eer", "allpairs_eer"], "Feature / Z / Binary EER")
    line_plot("feature_gap_over_training.png", ["feature_gap"], "Feature Gap")
    line_plot("z_gap_over_training.png", ["z_gap"], "Z Gap")
    line_plot("binary_gate_allpairs_over_training.png", ["full1024_gate_eer", "allpairs_eer"], "Binary Gate / Allpairs")
    line_plot("overlap_over_training.png", ["overlap_proxy"], "Overlap")
    line_plot("ctm_eer_over_training.png", ["recomputed_ctm_stolen_key_eer"], "CTM EER")
    line_plot("recomputed_vs_frozen_ctm.png", ["recomputed_ctm_stolen_key_eer", "frozen_ctm_stolen_key_eer"], "Recomputed vs Frozen CTM")
    line_plot("unknown_vs_ctm_eer.png", ["unknown_key_eer", "recomputed_ctm_stolen_key_eer"], "Unknown vs CTM")
    line_plot("bitflip_vs_ctm_eer.png", ["bit_flip_vs_R0", "recomputed_ctm_stolen_key_eer"], "Bit Flip vs CTM")

    plt.figure(figsize=(6, 5))
    plt.scatter(series("full1024_gate_eer"), series("recomputed_ctm_stolen_key_eer"))
    plt.xlabel("full1024_gate_eer")
    plt.ylabel("recomputed_ctm_stolen_key_eer")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "gate_vs_ctm_eer.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    previous = [
        GUARD["main_ctm_stolen_key_eer"],
        GUARD["ctm_aware_retrain_v3_eer"],
        GUARD["binary_head_v3_recomputed_eer"],
        GUARD["joint_v2_real_best_eer"],
        GUARD["proxy_distillation_best_eer"],
        min([ffloat(r.get("recomputed_ctm_stolen_key_eer"), 999.0) for r in rows] or [math.nan]),
    ]
    plt.bar(["main", "ctm-v3", "head-v3", "joint-v2", "proxy-distill", "repr-v1"], previous)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "repr_vs_previous_best.png", dpi=160)
    plt.close()

    heat_keys = ["safe_feasible", "strict_deploy", "feature_space_improved", "z_space_improved", "binary_space_improved"]
    heat = np.asarray([[1.0 if bool(r.get(k)) else 0.0 for k in heat_keys] for r in rows], dtype=np.float32)
    plt.figure(figsize=(7, max(4, len(rows) * 0.25)))
    plt.imshow(heat, aspect="auto", vmin=0, vmax=1)
    plt.yticks(range(len(rows)), labels, fontsize=6)
    plt.xticks(range(len(heat_keys)), heat_keys, rotation=30, ha="right")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "guardrail_heatmap.png", dpi=160)
    plt.close()
    return True


def run_py_compile() -> bool:
    passed = True
    for name in PY_COMPILE_FILES:
        try:
            py_compile.compile(str(STAGE_ROOT / name), doraise=True)
        except Exception as exc:
            passed = False
            print(f"py_compile failed for {name}: {exc}", flush=True)
    return passed


def remove_pycache() -> None:
    for path in STAGE_ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def terminal_summary(decision: dict[str, Any], audit: dict[str, Any]) -> None:
    print(MODE_LINE)
    print("new files:")
    for path in list_new_files():
        print(f"  {path}")
    print(f"loaded resources: {audit.get('loaded_resources', [])}")
    print(f"missing sources: {audit.get('missing_sources', [])}")
    print(f"real image training {decision.get('real_image_training')}")
    print(f"R0 reproduced {decision.get('r0_reproduced')}")
    print(f"Z0 reproduced {decision.get('z0_reproduced')}")
    print(f"dataloader available {decision.get('dataloader_available')}")
    print(f"identity-balanced sampler available {decision.get('identity_balanced_sampler_available')}")
    print(f"layer4 located {decision.get('layer4_located')}")
    print(f"hash head located {decision.get('hash_head_located')}")
    print(f"stage0 bottleneck type {decision.get('stage0_bottleneck_type')}")
    print(f"groups run {decision.get('num_groups_run')}")
    print(f"checkpoints evaluated {decision.get('num_checkpoints_evaluated')}")
    print(f"best candidate group/checkpoint {decision.get('best_candidate_group')} / {decision.get('best_candidate_checkpoint')}")
    print(f"best candidate role {decision.get('best_candidate_role')}")
    print(f"best feature EER {decision.get('best_feature_eer')}")
    print(f"best z EER {decision.get('best_z_eer')}")
    print(f"best gate EER {decision.get('best_gate_eer')}")
    print(f"best allpairs EER {decision.get('best_allpairs_eer')}")
    print(f"best overlap {decision.get('best_overlap')}")
    print(f"best frozen CTM EER {decision.get('best_frozen_ctm_eer')}")
    print(f"best recomputed CTM EER {decision.get('best_recomputed_ctm_eer')}")
    print(f"best unknown {decision.get('best_unknown')}")
    print(f"best revocation {decision.get('best_revocation')}")
    print(f"best bit flip {decision.get('best_bit_flip')}")
    print(f"exceeds main CTM {decision.get('exceeds_main_ctm')}")
    print(f"exceeds CTM-aware retrain v3 {decision.get('exceeds_ctm_aware_retrain_v3')}")
    print(
        "feature/z/binary space improved "
        f"{decision.get('feature_space_improved')}/{decision.get('z_space_improved')}/{decision.get('binary_space_improved')}"
    )
    print(f"security failure observed {decision.get('security_failure_observed')}")
    print(f"stability failure observed {decision.get('stability_failure_observed')}")
    print(f"recommend_representation_learning_v2 {decision.get('recommend_representation_learning_v2')}")
    print(f"recommend_ctm_finetune {decision.get('recommend_ctm_finetune')}")
    print(f"recommend_stop_performance_optimization {decision.get('recommend_stop_performance_optimization')}")
    print(f"report path {REPORTS_DIR / 'ctm_compatible_representation_learning_v1_report.md'}")
    print(f"py_compile passed {decision.get('py_compile_passed')}")
    print(f"conclusion: {decision.get('recommendation_text')}")


def main() -> None:
    print(MODE_LINE, flush=True)
    set_seed()
    ensure_dirs()
    write_readme()
    audit = resource_audit()
    py_compile_passed_pre = run_py_compile()
    if TORCH_IMPORT_ERROR is not None:
        decision = invalid_outputs(f"torch import failed: {TORCH_IMPORT_ERROR}", audit, py_compile_passed=py_compile_passed_pre)
        terminal_summary(decision, audit)
        return
    required = [ALIGNED_CHECKPOINT, BASELINE_TRAIN_NPZ, BASELINE_TEST_NPZ]
    missing_required = [str(path) for path in required if not path.exists()]
    if missing_required:
        decision = invalid_outputs(f"required inputs missing: {missing_required}", audit, py_compile_passed=py_compile_passed_pre)
        terminal_summary(decision, audit)
        return
    try:
        baseline_train = load_npz_split(BASELINE_TRAIN_NPZ, "train")
        baseline_test = load_npz_split(BASELINE_TEST_NPZ, "test")
        loaders, dataloader_audit = build_dataloaders(
            baseline_train,
            baseline_test,
            DATASET_CANDIDATES,
            p=16,
            k=4,
            export_batch_size=EXPORT_BATCH_SIZE,
            max_batches=MAX_TRAIN_BATCHES,
        )
        write_json(RESULTS_DIR / "dataloader_audit.json", dataloader_audit)
    except Exception as exc:
        decision = invalid_outputs(f"dataloader construction failed: {exc}", audit, py_compile_passed=py_compile_passed_pre)
        terminal_summary(decision, audit)
        return
    try:
        mask, mask_audit_rows = load_ctm_mask(PER_BIT_TARGET)
        write_csv(RESULTS_DIR / "ctm_mask_audit.csv", mask_audit_rows)
    except Exception as exc:
        decision = invalid_outputs(f"selected bits / CTM mask unavailable: {exc}", audit, py_compile_passed=py_compile_passed_pre)
        terminal_summary(decision, audit)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        z0_model, model_audit = load_real_model(ALIGNED_CHECKPOINT, BIO_ROOT)
        z0_model.to(device)
        write_json(RESULTS_DIR / "model_scope_audit.json", model_audit)
    except Exception as exc:
        decision = invalid_outputs(f"model wrapper failed: {exc}", audit, py_compile_passed=py_compile_passed_pre)
        terminal_summary(decision, audit)
        return
    try:
        z0_report, _, stage0 = z0_reproduction(z0_model, loaders, baseline_train, baseline_test, mask, device)
        write_stage0_outputs(stage0)
    except Exception as exc:
        decision = invalid_outputs(f"Z0 reproduction failed: {exc}", audit, py_compile_passed=py_compile_passed_pre)
        terminal_summary(decision, audit)
        return

    groups = get_groups()
    if not model_audit.get("layer4_located"):
        for group in groups:
            group["notes"] = "layer4 not located; scope falls back to head/classifier/arcface only"
    write_config(groups)
    write_csv(
        RESULTS_DIR / "training_config_table.csv",
        [{"group_name": g["group_name"], "epochs": g.get("epochs"), "conditional": g.get("conditional", False), "config": g.get("config")} for g in groups],
    )

    summary_rows: list[dict[str, Any]] = []
    training_trace: list[dict[str, Any]] = []
    loss_trace: list[dict[str, Any]] = []
    hard_pair_rows: list[dict[str, Any]] = []
    add_r0_z0_rows(summary_rows, stage0, z0_report)

    ran_groups: list[str] = []
    for group in groups:
        if group.get("conditional"):
            g5_rows = [row for row in summary_rows if row.get("group_name") == "G5_G4_Light_CTM_Compatible"]
            g5_signal = any(row.get("progress_role") in {"strict_deploy", "effective_representation_progress", "raw_geometry_improved_ctm_not_yet", "ctm_improved_but_geometry_failed"} for row in g5_rows)
            if not g5_signal:
                print("[G6_G5_Security_Finetune] skipped: G5 did not show a candidate/progress signal", flush=True)
                continue
        try:
            rows = train_group(
                group,
                loaders,
                baseline_train,
                baseline_test,
                mask,
                stage0,
                model_audit,
                device,
                summary_rows,
                training_trace,
                loss_trace,
                hard_pair_rows,
            )
            if rows:
                ran_groups.append(group["group_name"])
        except Exception as exc:
            error_row = {
                "group_name": group["group_name"],
                "epoch": -1,
                "checkpoint_tag": "eval_failed",
                "trainable_scope": "failed",
                "loss_config": group.get("config", {}),
                "real_image_training": True,
                "layer4_grad_nonzero": False,
                "hash_head_grad_nonzero": False,
                "export_from_real_checkpoint": False,
                "safe_feasible": False,
                "strict_deploy": False,
                "progress_role": "not_candidate",
                "candidate_status": "diagnostic_only",
                "guardrail_failed_reasons": "group_training_failed",
                "notes": f"group failed: {exc}",
            }
            summary_rows.append(error_row)
            print(f"[{group['group_name']}] failed but continuing: {exc}", flush=True)

    append_eval_tables(summary_rows)
    write_csv(RESULTS_DIR / "representation_learning_v1_summary.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_representation_learning_v1.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "real_training_trace.csv", training_trace)
    write_csv(RESULTS_DIR / "loss_trace.csv", loss_trace)
    write_csv(RESULTS_DIR / "hard_pair_stats.csv", hard_pair_rows)

    best = select_best(summary_rows)
    best_payload = {
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("progress_role"),
        "selection_rule": "role priority, then CTM EER, gate/allpairs, bit flip, weighted gap",
        "best_row": best,
    }
    write_json(RESULTS_DIR / "best_representation_candidate.json", best_payload)
    py_compile_passed = run_py_compile()
    plots_ok = make_plots(summary_rows)
    decision = decision_report(summary_rows, best, audit, dataloader_audit, model_audit, z0_report, stage0, py_compile_passed)
    decision["plots_skipped"] = not plots_ok
    decision["groups_run"] = ran_groups
    write_json(RESULTS_DIR / "representation_learning_v1_decision_report.json", decision)
    write_report(decision, summary_rows, best, stage0)
    remove_pycache()
    terminal_summary(decision, audit)


if __name__ == "__main__":
    main()
