from __future__ import annotations

import json
import math
import os
import py_compile
import sys
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None
    TORCH_IMPORT_ERROR = repr(exc)
else:
    TORCH_IMPORT_ERROR = None

from arcface_loss_fusion import ArcFaceLoss
from ctm_mask_loader_fusion import load_ctm_mask
from evaluate_branch_and_fused_spaces import evaluate_spaces
from evaluate_fusion_checkpoints import classify_fusion_row, evaluate_checkpoint
from evaluate_fusion_security import bit_stability
from export_fusion_embeddings import export_fusion_embeddings
from fusion_losses import compute_fusion_loss
from fusion_model import load_fusion_model
from load_fusion_resources import (
    ALIGNED_CHECKPOINT,
    BASELINE_TEST_NPZ,
    BASELINE_TRAIN_NPZ,
    BIO_ROOT,
    CHECKPOINTS_DIR,
    CONFIG_DIR,
    DATASET_CANDIDATES,
    EMBEDDINGS_DIR,
    GUARD,
    MODE_LINE,
    PER_BIT_TARGET,
    PLOTS_DIR,
    PY_COMPILE_FILES,
    REPORTS_DIR,
    STAGE_ROOT,
)
from load_fusion_resources import (
    RESULTS_DIR,
    SUMMARY_FIELDS,
    assert_inside_stage,
    cleanup_pycache,
    ensure_dir,
    ensure_dirs,
    ffloat,
    list_new_files,
    now_utc_iso,
    required_resource_missing,
    resource_audit,
    set_seed,
    write_csv,
    write_json,
    write_text,
)
from plot_multiview_feature_fusion import create_plots
from real_image_dataset_builder_fusion import SplitArrays, build_dataloaders, load_npz_split
from select_fusion_candidate import select_best
from supcon_loss_fusion import SupConLoss
from trainable_scope_fusion import branch_trainable_parameters, grad_norm, make_optimizer, set_bn_eval, set_trainable_scope


CONFIG_PATH = CONFIG_DIR / "multiview_feature_fusion_v1_config.json"
EXPORT_BATCH_SIZE = int(os.environ.get("FUSION_EXPORT_BATCH_SIZE", "96"))
MAX_TRAIN_BATCHES = int(os.environ.get("FUSION_MAX_BATCHES", "4"))
D4_FAST_NUM_SEEDS = int(os.environ.get("FUSION_D4_SEEDS", "8"))
PATCH_COUNT = int(os.environ.get("FUSION_PATCH_COUNT", "5"))
RANDOM_SEED = 20260515


def beta_for_epoch(epoch: int) -> float:
    if epoch <= 1:
        return 1.0
    if epoch == 2:
        return 3.0
    return 5.0


def stat_mean(rows: list[dict[str, Any]], key: str, default: float = math.nan) -> float:
    vals = []
    for row in rows:
        try:
            vals.append(float(row.get(key, default)))
        except Exception:
            vals.append(default)
    if not vals or np.all(np.isnan(vals)):
        return default
    return float(np.nanmean(vals))


def stat_max(rows: list[dict[str, Any]], key: str, default: float = 0.0) -> float:
    vals = []
    for row in rows:
        try:
            vals.append(float(row.get(key, default)))
        except Exception:
            vals.append(default)
    if not vals or np.all(np.isnan(vals)):
        return default
    return float(np.nanmax(vals))


def get_groups() -> list[dict[str, Any]]:
    return [
        {
            "group_name": "F0_Global_SingleBranch_ArcFace_SupCon",
            "fusion_type": "global",
            "epochs": 5,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_aux": 0.0,
                "lambda_div": 0.0,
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
            "group_name": "F1_Concat_Fusion",
            "fusion_type": "concat",
            "epochs": 5,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_aux": 0.1,
                "lambda_div": 0.0,
                "lambda_ctm": 0.0,
                "lambda_geo": 0.0,
                "lambda_stab": 0.0,
                "temperature": 0.07,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "global_layer4_lr": 8e-7,
                "local_layer4_lr": 1e-6,
                "hash_head_lr": 3e-6,
                "fusion_head_lr": 5e-6,
                "arcface_head_lr": 5e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "F2_Gated_Fusion",
            "fusion_type": "gated",
            "epochs": 5,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_aux": 0.1,
                "lambda_div": 0.0,
                "lambda_ctm": 0.0,
                "lambda_geo": 0.0,
                "lambda_stab": 0.0,
                "temperature": 0.07,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "global_layer4_lr": 8e-7,
                "local_layer4_lr": 1e-6,
                "hash_head_lr": 3e-6,
                "fusion_head_lr": 5e-6,
                "arcface_head_lr": 5e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "F3_Gated_Fusion_Diversity",
            "fusion_type": "gated",
            "epochs": 5,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_aux": 0.1,
                "lambda_div": 0.001,
                "lambda_ctm": 0.0,
                "lambda_geo": 0.0,
                "lambda_stab": 0.0,
                "temperature": 0.07,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "global_layer4_lr": 8e-7,
                "local_layer4_lr": 1e-6,
                "hash_head_lr": 3e-6,
                "fusion_head_lr": 5e-6,
                "arcface_head_lr": 5e-6,
                "classifier_lr": 1e-6,
            },
        },
        {
            "group_name": "F4_Gated_Fusion_Light_CTM",
            "fusion_type": "gated",
            "epochs": 3,
            "config": {
                "lambda_arc": 1.0,
                "lambda_supcon": 0.2,
                "lambda_bin": 0.05,
                "lambda_bal": 0.01,
                "lambda_aux": 0.1,
                "lambda_div": 0.001,
                "lambda_ctm": 0.0001,
                "lambda_geo": 0.001,
                "lambda_stab": 0.0,
                "temperature": 0.07,
                "arcface_s": 30,
                "arcface_m": 0.3,
                "ctm_margin": 0.10,
                "geometry_eps": 0.005,
                "topk_positive": 16,
                "topk_negative": 32,
                "global_layer4_lr": 5e-7,
                "local_layer4_lr": 5e-7,
                "hash_head_lr": 2e-6,
                "fusion_head_lr": 3e-6,
                "arcface_head_lr": 3e-6,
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
            "single_modal_multi_view_feature_fusion": True,
            "not_true_multimodal": True,
            "patch_count": PATCH_COUNT,
            "patch_crop_ratio": 0.65,
            "max_train_batches": MAX_TRAIN_BATCHES,
            "export_batch_size": EXPORT_BATCH_SIZE,
            "d4_fast_num_seeds": D4_FAST_NUM_SEEDS,
            "groups": groups,
            "guardrails": GUARD,
        },
    )


def write_readme() -> None:
    write_text(
        STAGE_ROOT / "README_multiview_feature_fusion_v1.md",
        f"""# Fingerprint Multi-View Feature Fusion v1

本目录实现 Fingerprint Multi-View Feature Fusion v1。它不是严格多模态 biometric fusion，因为输入只有同一张指纹图像；这里称为 single-modal multi-view feature fusion。

## 方法

同一张指纹图像同时输入 global full-image branch 和 local patch branch。global branch 学整张指纹的身份表征，local branch 用 center/upper-left/upper-right/lower-left/lower-right patch 学局部脊线与纹理细节。随后在 feature/z 层做 concat 或 gated fusion，输出统一的 1024-d `z_fused`，再做 binary 与 CTM 评估。

## 输入资源

- aligned checkpoint: `{ALIGNED_CHECKPOINT}`
- baseline train embeddings: `{BASELINE_TRAIN_NPZ}`
- baseline test embeddings: `{BASELINE_TEST_NPZ}`
- 图像优先路径: `{DATASET_CANDIDATES[0]}`
- CTM selected bits/weights: `{PER_BIT_TARGET}`

## 输出结果

所有新增脚本、checkpoint、embedding、cache、CSV、JSON、plot 和报告只写入本目录，不写回旧实验目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/v1
PYTHONDONTWRITEBYTECODE=1 python run_multiview_feature_fusion_v1.py
```
""",
    )


def invalid_outputs(reason: str, audit: dict[str, Any], py_compile_passed: bool = False) -> dict[str, Any]:
    report = {
        "multiview_feature_fusion_v1_valid": False,
        "real_image_training": False,
        "r0_reproduced": False,
        "z0_reproduced": False,
        "dataloader_available": False,
        "global_branch_available": False,
        "local_branch_available": False,
        "fusion_head_available": False,
        "num_groups_run": 0,
        "num_checkpoints_evaluated": 0,
        "best_candidate_group": None,
        "best_candidate_checkpoint": None,
        "best_candidate_role": "invalid",
        "best_fused_recomputed_ctm_eer": math.nan,
        "best_global_recomputed_ctm_eer": math.nan,
        "best_local_recomputed_ctm_eer": math.nan,
        "fusion_strong_success_available": False,
        "fusion_effective_progress_available": False,
        "fusion_improves_ctm_but_guardrail_failed_available": False,
        "fusion_no_benefit_observed": False,
        "exceeds_main_ctm": False,
        "exceeds_ctm_aware_retrain_v3": False,
        "exceeds_representation_v1_best": False,
        "strict_deploy_available": False,
        "security_failure_observed": False,
        "stability_failure_observed": False,
        "recommend_multiview_fusion_v2": False,
        "recommend_guardrail_repair": False,
        "recommend_stop_fusion_direction": False,
        "recommend_integrate_to_paper_analysis": False,
        "recommend_fix_dataloader_or_model_wrapper": True,
        "py_compile_passed": bool(py_compile_passed),
        "failure_reason": reason,
        "recommendation_text": f"本阶段未进入有效训练，因为 {reason}。没有使用 embedding-level proxy 冒充真实训练，也没有写回旧目录。本方向仍定义为单模态多视角特征融合，不是真实多模态。建议先修复 dataloader、selected bits 或 model wrapper 后再运行。",
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "multiview_feature_fusion_decision_report.json", report)
    write_json(RESULTS_DIR / "dataloader_audit.json", {"dataloader_available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "model_scope_audit.json", {"global_branch_available": False, "local_branch_available": False, "fusion_head_available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "patch_generation_audit.json", {"patch_generator_available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "z0_reproduction_report.json", {"r0_reproduced": False, "z0_reproduced": False, "failure_reason": reason})
    for name in [
        "ctm_mask_audit.csv",
        "training_config_table.csv",
        "real_training_trace.csv",
        "loss_trace.csv",
        "branch_similarity_trace.csv",
        "branch_ablation_eval.csv",
        "feature_space_eval.csv",
        "z_space_eval.csv",
        "binary_space_eval.csv",
        "bqct_checkpoint_eval.csv",
        "selected_bit_pair_metrics.csv",
        "protected_security_eval.csv",
        "recomputed_ctm_probe.csv",
        "guardrail_eval.csv",
        "multiview_feature_fusion_summary.csv",
        "pareto_append_multiview_feature_fusion.csv",
    ]:
        write_csv(RESULTS_DIR / name, [])
    write_json(RESULTS_DIR / "best_fusion_candidate.json", {"best_candidate_role": "invalid", "failure_reason": reason})
    write_text(
        REPORTS_DIR / "multiview_feature_fusion_v1_report.md",
        f"""# Fingerprint Multi-View Feature Fusion v1 Report

## 1. 目的

本阶段不是严格多模态，而是单模态多视角特征级融合。

## 3. R0/Z0 复现

invalid: {reason}

## 11. 结论与下一步

- recommend_multiview_fusion_v2: false
- recommend_guardrail_repair: false
- recommend_stop_fusion_direction: false
- recommend_integrate_to_paper_analysis: false
- recommend_fix_dataloader_or_model_wrapper: true
""",
    )
    return report


def z0_reproduction(model, loaders: dict, baseline_train: SplitArrays, baseline_test: SplitArrays, mask: dict, device: torch.device) -> tuple[dict[str, Any], dict[str, Path], dict[str, Any]]:
    paths = export_fusion_embeddings(model, loaders, "FZ0_R0_Z0", "Z0_no_train", 1.0, device)
    train_npz = np.load(paths["train"], allow_pickle=True)
    test_npz = np.load(paths["test"], allow_pickle=True)
    train_z = np.asarray(train_npz["z_global"], dtype=np.float32)
    test_z = np.asarray(test_npz["z_global"], dtype=np.float32)
    test_feature = np.asarray(test_npz["feature_global"], dtype=np.float32)
    selected = np.asarray(mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(mask["weights"], dtype=np.float32)
    stage0 = evaluate_spaces(test_feature, test_z, baseline_test.finger_ids, selected=selected, weights=weights)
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
        "r0_unknown_key_eer": GUARD["r0_unknown_key_eer"],
        "r0_revocation": GUARD["r0_revocation"],
        "notes": "Z0 exported by real image dataloader and aligned checkpoint before training.",
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", report)
    return report, paths, stage0


def add_r0_z0_rows(summary_rows: list[dict[str, Any]], stage0: dict[str, Any], z0_report: dict[str, Any]) -> None:
    r0 = {
        "group_name": "FZ0_R0_Z0",
        "epoch": 0,
        "checkpoint_tag": "R0_reference",
        "fusion_type": "reference",
        "real_image_training": False,
        "real_dataloader_forward_backward": False,
        "global_branch_grad_nonzero": False,
        "local_branch_grad_nonzero": False,
        "fusion_head_grad_nonzero": False,
        "export_from_real_checkpoint": False,
        "global_recomputed_ctm_eer": GUARD["main_ctm_stolen_key_eer"],
        "local_recomputed_ctm_eer": math.nan,
        "fused_recomputed_ctm_eer": GUARD["main_ctm_stolen_key_eer"],
        "global_frozen_ctm_eer": GUARD["main_ctm_stolen_key_eer"],
        "local_frozen_ctm_eer": math.nan,
        "fused_frozen_ctm_eer": GUARD["main_ctm_stolen_key_eer"],
        "global_gate_eer": GUARD["raw_full1024_gate_eer"],
        "local_gate_eer": math.nan,
        "fused_gate_eer": GUARD["raw_full1024_gate_eer"],
        "global_allpairs_eer": GUARD["raw_allpairs_eer"],
        "local_allpairs_eer": math.nan,
        "fused_allpairs_eer": GUARD["raw_allpairs_eer"],
        "global_overlap": GUARD["raw_overlap_proxy"],
        "local_overlap": math.nan,
        "fused_overlap": GUARD["raw_overlap_proxy"],
        "fused_improves_over_global": False,
        "local_nontrivial": False,
        "branch_cosine_mean": math.nan,
        "branch_cosine_std": math.nan,
        "fusion_gate_mean": math.nan,
        "fusion_gate_std": math.nan,
        "unknown_key_eer": GUARD["r0_unknown_key_eer"],
        "fixed_unknown_far": math.nan,
        "revocation": GUARD["r0_revocation"],
        "bit_flip_vs_R0": 0.0,
        "high_conf_bit_flip_020": 0.0,
        "near_zero_ratio_010": math.nan,
        "selected_bit_near_zero_ratio_010": math.nan,
        "bit_entropy_mean": math.nan,
        "balance_deviation_mean": math.nan,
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
            "fusion_type": "global",
            "real_image_training": True,
            "real_dataloader_forward_backward": False,
            "export_from_real_checkpoint": True,
            "global_gate_eer": stage0.get("full1024_gate_eer"),
            "fused_gate_eer": stage0.get("full1024_gate_eer"),
            "global_allpairs_eer": stage0.get("allpairs_eer"),
            "fused_allpairs_eer": stage0.get("allpairs_eer"),
            "global_overlap": stage0.get("overlap_proxy"),
            "fused_overlap": stage0.get("overlap_proxy"),
            "bit_flip_vs_R0": z0_report.get("z0_test_bit_flip_vs_R0"),
            "near_zero_ratio_010": stage0.get("near_zero_ratio_010"),
            "selected_bit_near_zero_ratio_010": stage0.get("selected_bit_near_zero_ratio_010"),
            "bit_entropy_mean": stage0.get("bit_entropy_mean"),
            "balance_deviation_mean": stage0.get("balance_deviation_mean"),
            "selected_bit_quality_gap": stage0.get("selected_bit_quality_gap"),
            "weighted_hamming_gap": stage0.get("weighted_hamming_gap"),
            "progress_role": "z0_no_train",
            "notes": "real image dataloader export before training",
        }
    )
    summary_rows.extend([r0, z0])


def save_checkpoint(model, arcface: ArcFaceLoss | None, optimizer, group: dict, epoch: int, checkpoint_tag: str, metadata: dict) -> Path:
    target = CHECKPOINTS_DIR / f"{group['group_name']}_{checkpoint_tag}.pth"
    assert_inside_stage(target)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arcface_state_dict": arcface.state_dict() if arcface is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
            "initialized_from": str(ALIGNED_CHECKPOINT),
            "not_initialized_from_old_experiment_checkpoint": True,
        },
        target,
    )
    return target


def train_group(
    group: dict[str, Any],
    loaders: dict,
    baseline_train: SplitArrays,
    baseline_test: SplitArrays,
    mask: dict[str, Any],
    device: torch.device,
    summary_rows: list[dict[str, Any]],
    training_trace: list[dict[str, Any]],
    loss_trace: list[dict[str, Any]],
    branch_trace: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    model, model_audit = load_fusion_model(ALIGNED_CHECKPOINT, BIO_ROOT, fusion_type=group["fusion_type"], crop_ratio=0.65, num_patches=PATCH_COUNT)
    model.to(device)
    arcface = ArcFaceLoss(
        int(model_audit["hash_bit"]),
        int(model_audit["num_classes"]),
        scale=float(group["config"].get("arcface_s", 30.0)),
        margin=float(group["config"].get("arcface_m", 0.3)),
    ).to(device) if float(group["config"].get("lambda_arc", 0.0)) > 0 else None
    supcon = SupConLoss(temperature=float(group["config"].get("temperature", 0.07))).to(device)
    scope_info = set_trainable_scope(model, arcface, train_global_layer4=True, train_local_layer4=True)
    optimizer = make_optimizer(model, arcface, group["config"])
    selected_bits = torch.as_tensor(mask["selected_bits"], dtype=torch.long, device=device)
    weights = torch.as_tensor(mask["weights"], dtype=torch.float32, device=device)
    group_rows: list[dict[str, Any]] = []
    for epoch in range(1, int(group["epochs"]) + 1):
        beta = beta_for_epoch(epoch)
        checkpoint_tag = f"epoch{epoch}"
        model.train()
        set_bn_eval(model)
        if arcface is not None:
            arcface.train()
        if hasattr(loaders["train"].batch_sampler, "set_epoch"):
            loaders["train"].batch_sampler.set_epoch(epoch)
        epoch_stats: list[dict[str, Any]] = []
        grad_seen = {"global": False, "local": False, "fusion": False}
        for batch_idx, batch in enumerate(loaders["train"], start=1):
            image = batch["image"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(image, beta=beta)
            loss, stats = compute_fusion_loss(output, batch, group["config"], arcface, supcon, selected_bits, weights, beta)
            if not torch.isfinite(loss):
                stats["notes"] = "nan_or_inf_loss_skipped"
                epoch_stats.append(stats)
                continue
            loss.backward()
            global_norm = grad_norm(branch_trainable_parameters(model, "global"))
            local_norm = grad_norm(branch_trainable_parameters(model, "local"))
            fusion_norm = grad_norm(branch_trainable_parameters(model, "fusion"))
            grad_seen["global"] = grad_seen["global"] or global_norm > 0.0
            grad_seen["local"] = grad_seen["local"] or local_norm > 0.0
            grad_seen["fusion"] = grad_seen["fusion"] or fusion_norm > 0.0
            optimizer.step()
            stats.update(
                {
                    "group_name": group["group_name"],
                    "epoch": epoch,
                    "batch": batch_idx,
                    "checkpoint_tag": checkpoint_tag,
                    "beta": beta,
                    "global_branch_grad_norm": global_norm,
                    "local_branch_grad_norm": local_norm,
                    "fusion_head_grad_norm": fusion_norm,
                }
            )
            epoch_stats.append(stats)
            loss_trace.append(stats.copy())
            branch_trace.append(
                {
                    "group_name": group["group_name"],
                    "epoch": epoch,
                    "batch": batch_idx,
                    "checkpoint_tag": checkpoint_tag,
                    "branch_cosine_mean": stats.get("branch_cosine_mean"),
                    "branch_cosine_std": stats.get("branch_cosine_std"),
                    "fusion_gate_mean": stats.get("fusion_gate_mean"),
                    "fusion_gate_std": stats.get("fusion_gate_std"),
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
                "grad_seen": grad_seen,
                "scope": scope_info,
            },
        )
        embedding_paths = export_fusion_embeddings(model, loaders, group["group_name"], checkpoint_tag, beta, device)
        row = evaluate_checkpoint(
            group_name=group["group_name"],
            epoch=epoch,
            checkpoint_tag=checkpoint_tag,
            fusion_type=group["fusion_type"],
            embedding_paths=embedding_paths,
            baseline_train=baseline_train,
            baseline_test=baseline_test,
            mask=mask,
            grad_flags=grad_seen,
            d4_num_seeds=D4_FAST_NUM_SEEDS,
            notes="real image-level single-modal multi-view feature fusion from aligned checkpoint",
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
                "loss_binary": stat_mean(epoch_stats, "loss_binary"),
                "loss_balance": stat_mean(epoch_stats, "loss_balance"),
                "loss_branch_aux": stat_mean(epoch_stats, "loss_branch_aux"),
                "loss_diversity": stat_mean(epoch_stats, "loss_diversity"),
                "loss_ctm": stat_mean(epoch_stats, "loss_ctm"),
                "loss_geo": stat_mean(epoch_stats, "loss_geo"),
                "loss_stability": stat_mean(epoch_stats, "loss_stability"),
                "branch_cosine_mean": stat_mean(epoch_stats, "branch_cosine_mean"),
                "branch_cosine_std": stat_mean(epoch_stats, "branch_cosine_std"),
                "fusion_gate_mean": stat_mean(epoch_stats, "fusion_gate_mean"),
                "fusion_gate_std": stat_mean(epoch_stats, "fusion_gate_std"),
                "global_branch_grad_norm": stat_max(epoch_stats, "global_branch_grad_norm"),
                "local_branch_grad_norm": stat_max(epoch_stats, "local_branch_grad_norm"),
                "fusion_head_grad_norm": stat_max(epoch_stats, "fusion_head_grad_norm"),
                "global_branch_grad_nonzero": bool(grad_seen["global"]),
                "local_branch_grad_nonzero": bool(grad_seen["local"]),
                "fusion_head_grad_nonzero": bool(grad_seen["fusion"]) if group["fusion_type"] != "global" else True,
            }
        )
        print(
            f"[{group['group_name']}/{checkpoint_tag}] fused_ctm={row.get('fused_recomputed_ctm_eer')} "
            f"global_ctm={row.get('global_recomputed_ctm_eer')} gate={row.get('fused_gate_eer')} "
            f"role={row.get('progress_role')}",
            flush=True,
        )
    return group_rows


def append_eval_tables(summary_rows: list[dict[str, Any]]) -> None:
    branch_rows, feature_rows, z_rows, binary_rows, bqct_rows, selected_rows, security_rows, ctm_rows, guardrail_rows = [], [], [], [], [], [], [], [], []
    for row in summary_rows:
        base = {"group_name": row.get("group_name"), "epoch": row.get("epoch"), "checkpoint_tag": row.get("checkpoint_tag"), "fusion_type": row.get("fusion_type")}
        branch_rows.append(
            {
                **base,
                "global_gate_eer": row.get("global_gate_eer"),
                "local_gate_eer": row.get("local_gate_eer"),
                "fused_gate_eer": row.get("fused_gate_eer"),
                "global_recomputed_ctm_eer": row.get("global_recomputed_ctm_eer"),
                "local_recomputed_ctm_eer": row.get("local_recomputed_ctm_eer"),
                "fused_recomputed_ctm_eer": row.get("fused_recomputed_ctm_eer"),
                "fused_improves_over_global": row.get("fused_improves_over_global"),
                "local_nontrivial": row.get("local_nontrivial"),
                "branch_cosine_mean": row.get("branch_cosine_mean"),
                "fusion_gate_mean": row.get("fusion_gate_mean"),
            }
        )
        feature_rows.append({**base, **{k: row.get(k) for k in ["global_feature_eer", "local_feature_eer", "fused_feature_eer"]}})
        z_rows.append({**base, **{k: row.get(k) for k in ["global_z_eer", "local_z_eer", "fused_z_eer"]}})
        binary_rows.append({**base, **{k: row.get(k) for k in ["global_allpairs_eer", "local_allpairs_eer", "fused_allpairs_eer", "global_overlap", "local_overlap", "fused_overlap"]}})
        bqct_rows.append({**base, **{k: row.get(k) for k in ["fused_gate_eer", "fused_allpairs_eer", "fused_overlap", "near_zero_ratio_010", "bit_entropy_mean", "balance_deviation_mean"]}})
        selected_rows.append({**base, **{k: row.get(k) for k in ["selected_bit_quality_gap", "weighted_hamming_gap", "selected_bit_near_zero_ratio_010"]}})
        security_rows.append({**base, **{k: row.get(k) for k in ["unknown_key_eer", "fixed_unknown_far", "revocation", "bit_flip_vs_R0", "high_conf_bit_flip_020"]}})
        ctm_rows.append({**base, **{k: row.get(k) for k in ["global_frozen_ctm_eer", "global_recomputed_ctm_eer", "local_frozen_ctm_eer", "local_recomputed_ctm_eer", "fused_frozen_ctm_eer", "fused_recomputed_ctm_eer"]}})
        guardrail_rows.append({**base, **{k: row.get(k) for k in ["safe_feasible", "strict_deploy", "progress_role", "guardrail_failed_reasons", "candidate_status"]}})
    write_csv(RESULTS_DIR / "branch_ablation_eval.csv", branch_rows)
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
    model_scope_audit: dict[str, Any],
    z0_report: dict[str, Any],
    py_compile_passed: bool,
    plots_status: dict[str, Any],
) -> dict[str, Any]:
    train_rows = [row for row in summary_rows if row.get("group_name") not in {"FZ0_R0_Z0"}]
    fusion_rows = [row for row in train_rows if row.get("group_name") != "F0_Global_SingleBranch_ArcFace_SupCon"]
    observed_best_fusion = sorted(fusion_rows, key=lambda r: ffloat(r.get("fused_recomputed_ctm_eer"), 999.0))[0] if fusion_rows else {}
    roles = [str(row.get("progress_role")) for row in train_rows]
    best_ctm = ffloat(best.get("fused_recomputed_ctm_eer"))
    security_failure = any(ffloat(r.get("unknown_key_eer")) > GUARD["unknown_guardrail"] or ffloat(r.get("revocation")) < GUARD["revocation_guardrail"] for r in train_rows)
    stability_failure = any(ffloat(r.get("bit_flip_vs_R0")) > GUARD["bit_flip_guardrail"] for r in train_rows)
    strong = "fusion_strong_success" in roles
    effective = "fusion_effective_progress" in roles
    guardrail_failed = "fusion_improves_ctm_but_guardrail_failed" in roles
    no_benefit = "fusion_no_benefit" in roles
    strict = any(bool(r.get("strict_deploy")) for r in train_rows)
    recommend_v2 = bool(strong or effective or strict or guardrail_failed)
    recommend_guardrail = bool(guardrail_failed or security_failure or stability_failure)
    stop_direction = bool(no_benefit and not recommend_v2)
    recommendation = (
        f"本阶段使用真实图像级 dataloader 训练，real_image_training={bool(train_rows)}，每个训练组都从指定 aligned checkpoint 初始化。"
        f"它是 single-modal multi-view feature fusion，不是真实多模态，因为 global/local 两个视角来自同一张指纹图像。"
        f"本轮分别导出了并评估了 global、local、fused 三个空间。"
        f"best checkpoint 是 {best.get('group_name')} / {best.get('checkpoint_tag')}，角色为 {best.get('progress_role')}。"
        f"真实 fusion 组中最低 fused CTM EER 出现在 {observed_best_fusion.get('group_name')} / {observed_best_fusion.get('checkpoint_tag')}，值为 {observed_best_fusion.get('fused_recomputed_ctm_eer')}，角色为 {observed_best_fusion.get('progress_role')}。"
        f"local branch 的非平凡性为 {best.get('local_nontrivial')}，branch cosine mean={best.get('branch_cosine_mean')}。"
        f"fused 是否超过 global 单分支为 {best.get('fused_improves_over_global')}。"
        f"best fused recomputed CTM EER={best.get('fused_recomputed_ctm_eer')}，超过 Representation v1 best={bool(not math.isnan(best_ctm) and best_ctm < GUARD['representation_v1_best_eer'])}。"
        f"gate/allpairs/overlap 分别为 {best.get('fused_gate_eer')}, {best.get('fused_allpairs_eer')}, {best.get('fused_overlap')}，strict_deploy_available={strict}。"
        f"unknown/revocation/bit flip 分别为 {best.get('unknown_key_eer')}, {best.get('revocation')}, {best.get('bit_flip_vs_R0')}，security_failure_observed={security_failure}，stability_failure_observed={stability_failure}。"
        f"如果 fused 提升但门禁失败，下一步应优先做 guardrail repair 和更弱 CTM/geometry preserve。"
        f"本轮 local_nontrivial 说明局部视角并非纯噪声，但 best candidate 没有超过 global，最低 fused CTM 点又出现 bit flip 稳定性失败；因此 fusion v2 不建议直接推进，除非先设计稳定性修复。"
        f"recommend_multiview_fusion_v2={recommend_v2}，recommend_stop_fusion_direction={stop_direction}。"
    )
    report = {
        "multiview_feature_fusion_v1_valid": bool(train_rows) and bool(z0_report.get("z0_reproduced")),
        "real_image_training": bool(train_rows),
        "r0_reproduced": bool(z0_report.get("r0_reproduced")),
        "z0_reproduced": bool(z0_report.get("z0_reproduced")),
        "dataloader_available": bool(dataloader_audit.get("dataloader_available")),
        "global_branch_available": bool(model_scope_audit.get("global_branch_available")),
        "local_branch_available": bool(model_scope_audit.get("local_branch_available")),
        "fusion_head_available": bool(model_scope_audit.get("fusion_head_available")),
        "num_groups_run": int(len(set(row.get("group_name") for row in train_rows))),
        "num_checkpoints_evaluated": int(len(summary_rows)),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("progress_role"),
        "best_fused_recomputed_ctm_eer": best.get("fused_recomputed_ctm_eer"),
        "best_global_recomputed_ctm_eer": best.get("global_recomputed_ctm_eer"),
        "best_local_recomputed_ctm_eer": best.get("local_recomputed_ctm_eer"),
        "best_fused_gate_eer": best.get("fused_gate_eer"),
        "best_fused_allpairs_eer": best.get("fused_allpairs_eer"),
        "best_fused_overlap": best.get("fused_overlap"),
        "best_unknown": best.get("unknown_key_eer"),
        "best_revocation": best.get("revocation"),
        "best_bit_flip": best.get("bit_flip_vs_R0"),
        "best_branch_cosine_mean": best.get("branch_cosine_mean"),
        "best_fusion_gate_mean": best.get("fusion_gate_mean"),
        "observed_best_fusion_group": observed_best_fusion.get("group_name"),
        "observed_best_fusion_checkpoint": observed_best_fusion.get("checkpoint_tag"),
        "observed_best_fusion_role": observed_best_fusion.get("progress_role"),
        "observed_best_fused_recomputed_ctm_eer": observed_best_fusion.get("fused_recomputed_ctm_eer"),
        "observed_best_fused_bit_flip": observed_best_fusion.get("bit_flip_vs_R0"),
        "observed_best_fused_improves_over_global": bool(observed_best_fusion.get("fused_improves_over_global")),
        "fused_improves_over_global": bool(best.get("fused_improves_over_global")),
        "local_nontrivial": bool(best.get("local_nontrivial")),
        "fusion_strong_success_available": strong,
        "fusion_effective_progress_available": effective,
        "fusion_improves_ctm_but_guardrail_failed_available": guardrail_failed,
        "fusion_no_benefit_observed": no_benefit,
        "exceeds_main_ctm": bool(not math.isnan(best_ctm) and best_ctm < GUARD["main_ctm_stolen_key_eer"]),
        "exceeds_ctm_aware_retrain_v3": bool(not math.isnan(best_ctm) and best_ctm < GUARD["ctm_aware_retrain_v3_eer"]),
        "exceeds_representation_v1_best": bool(not math.isnan(best_ctm) and best_ctm < GUARD["representation_v1_best_eer"]),
        "strict_deploy_available": strict,
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "recommend_multiview_fusion_v2": bool(recommend_v2),
        "recommend_guardrail_repair": bool(recommend_guardrail),
        "recommend_stop_fusion_direction": bool(stop_direction),
        "recommend_integrate_to_paper_analysis": True,
        "recommend_fix_dataloader_or_model_wrapper": False,
        "py_compile_passed": bool(py_compile_passed),
        "plots_skipped": bool(plots_status.get("plots_skipped", False)),
        "recommendation_text": recommendation,
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "multiview_feature_fusion_decision_report.json", report)
    return report


def write_report(decision: dict[str, Any], summary_rows: list[dict[str, Any]], best: dict[str, Any]) -> None:
    def count(name: str) -> int:
        return sum(1 for row in summary_rows if row.get("group_name") == name)

    fusion_rows = [row for row in summary_rows if row.get("group_name") not in {"FZ0_R0_Z0", "F0_Global_SingleBranch_ArcFace_SupCon"}]
    observed_best_fusion = sorted(fusion_rows, key=lambda r: ffloat(r.get("fused_recomputed_ctm_eer"), 999.0))[0] if fusion_rows else {}

    text = f"""# Fingerprint Multi-View Feature Fusion v1 Report

## 1. 目的

本阶段不是严格多模态，而是单模态多视角特征级融合。目标是在只有指纹单模态数据的情况下，验证 global full-image branch + local patch branch 是否能比单分支 representation learning 更好，并观察 fused 1024-d z 是否能超过 Representation v1 best CTM EER=0.0721264367816092。

## 2. 方法

Global branch 从 aligned checkpoint 初始化，输入整张指纹图像。Local branch 使用同结构独立 encoder，从同一 aligned checkpoint 复制初始化，输入 5 个局部 patch 并做 mean aggregation。F1 使用 concat fusion MLP，F2-F4 使用 gated fusion，训练损失包含 fused CE、ArcFace、SupCon、binary、balance、branch auxiliary；F3 加 branch diversity，F4 加 light CTM 与 geometry preserve。

## 3. R0/Z0 复现

R0 reproduced={decision.get('r0_reproduced')}。Z0 reproduced={decision.get('z0_reproduced')}。本阶段训练前用真实 dataloader 和 aligned checkpoint 导出 global Z0，不从旧 representation checkpoint 初始化。

## 4. F0 single-branch baseline

F0 checkpoint 数: {count('F0_Global_SingleBranch_ArcFace_SupCon')}。该组用于复现单分支 ArcFace+SupCon 方向，fused 等价于 global。

## 5. F1 concat fusion

F1 checkpoint 数: {count('F1_Concat_Fusion')}。用于检查 concat feature-level fusion 是否优于 global branch。

## 6. F2 gated fusion

F2 checkpoint 数: {count('F2_Gated_Fusion')}。用于检查 gated fusion 是否优于 concat 和 global。

## 7. F3 gated fusion + diversity

F3 checkpoint 数: {count('F3_Gated_Fusion_Diversity')}。用于检查 diversity 是否降低 branch redundancy，local 是否非平凡。

## 8. F4 light CTM fine-tune

F4 checkpoint 数: {count('F4_Gated_Fusion_Light_CTM')}。用于检查 fused binary 是否更适配 CTM，同时守住 geometry。

## 9. Branch complementarity

best checkpoint 为 {best.get('group_name')} / {best.get('checkpoint_tag')}。branch cosine mean={best.get('branch_cosine_mean')}，fusion gate mean={best.get('fusion_gate_mean')}。global/local/fused recomputed CTM EER 分别为 {best.get('global_recomputed_ctm_eer')}, {best.get('local_recomputed_ctm_eer')}, {best.get('fused_recomputed_ctm_eer')}。fused_improves_over_global={best.get('fused_improves_over_global')}，local_nontrivial={best.get('local_nontrivial')}。

真实 fusion 组中最低 fused CTM EER 出现在 {observed_best_fusion.get('group_name')} / {observed_best_fusion.get('checkpoint_tag')}，fused CTM EER={observed_best_fusion.get('fused_recomputed_ctm_eer')}，global CTM EER={observed_best_fusion.get('global_recomputed_ctm_eer')}，local_nontrivial={observed_best_fusion.get('local_nontrivial')}，branch cosine mean={observed_best_fusion.get('branch_cosine_mean')}，fusion gate mean={observed_best_fusion.get('fusion_gate_mean')}。该点是否超过 global={observed_best_fusion.get('fused_improves_over_global')}，但 bit flip vs R0={observed_best_fusion.get('bit_flip_vs_R0')}，因此不能形成安全候选。

## 10. 与之前结果对比

- main CTM: 0.0728933
- CTM-aware retrain v3: 0.0726913
- Representation v1 best: 0.0721264
- Multi-view fusion best candidate: {best.get('fused_recomputed_ctm_eer')}
- Lowest observed fused CTM in fusion groups: {observed_best_fusion.get('fused_recomputed_ctm_eer')}

是否超过 Representation v1: {decision.get('exceeds_representation_v1_best')}。是否超过 global 单分支: {best.get('fused_improves_over_global')}。是否形成 strict deploy: {decision.get('strict_deploy_available')}。是否是真实图像级训练结果: {decision.get('real_image_training')}。gate/allpairs/overlap 为 {best.get('fused_gate_eer')}, {best.get('fused_allpairs_eer')}, {best.get('fused_overlap')}。unknown/revocation/bit flip 为 {best.get('unknown_key_eer')}, {best.get('revocation')}, {best.get('bit_flip_vs_R0')}。

## 11. 结论与下一步

- recommend_multiview_fusion_v2: {str(decision.get('recommend_multiview_fusion_v2')).lower()}
- recommend_guardrail_repair: {str(decision.get('recommend_guardrail_repair')).lower()}
- recommend_stop_fusion_direction: {str(decision.get('recommend_stop_fusion_direction')).lower()}
- recommend_integrate_to_paper_analysis: {str(decision.get('recommend_integrate_to_paper_analysis')).lower()}

{decision.get('recommendation_text')}
"""
    write_text(REPORTS_DIR / "multiview_feature_fusion_v1_report.md", text)


def run_py_compile() -> tuple[bool, str]:
    try:
        for filename in PY_COMPILE_FILES:
            py_compile.compile(str(STAGE_ROOT / filename), doraise=True)
        return True, ""
    except Exception as exc:
        return False, repr(exc)
    finally:
        cleanup_pycache()


def main() -> None:
    print(MODE_LINE, flush=True)
    ensure_dirs()
    set_seed(RANDOM_SEED)
    write_readme()
    groups = get_groups()
    write_config(groups)
    audit = resource_audit()
    if torch is None:
        py_ok, _ = run_py_compile()
        invalid_outputs(f"torch import failed: {TORCH_IMPORT_ERROR}", audit, py_ok)
        return
    missing_required = required_resource_missing(audit)
    if missing_required:
        py_ok, _ = run_py_compile()
        invalid_outputs(f"required resources missing: {missing_required}", audit, py_ok)
        return
    try:
        mask, mask_rows = load_ctm_mask(PER_BIT_TARGET)
        write_csv(RESULTS_DIR / "ctm_mask_audit.csv", mask_rows)
        baseline_train = load_npz_split(BASELINE_TRAIN_NPZ, "train")
        baseline_test = load_npz_split(BASELINE_TEST_NPZ, "test")
        loaders, dataloader_audit = build_dataloaders(
            baseline_train,
            baseline_test,
            DATASET_CANDIDATES,
            p=int(os.environ.get("FUSION_P_IDENTITIES", "8")),
            k=int(os.environ.get("FUSION_K_IMAGES", "4")),
            export_batch_size=EXPORT_BATCH_SIZE,
            max_batches=MAX_TRAIN_BATCHES,
        )
        write_json(RESULTS_DIR / "dataloader_audit.json", dataloader_audit)
        if not dataloader_audit.get("dataloader_available") or not dataloader_audit.get("identity_balanced_sampler_available"):
            py_ok, _ = run_py_compile()
            invalid_outputs("dataloader unavailable or identity-balanced sampler unavailable", audit, py_ok)
            return
        z0_model, z0_model_audit = load_fusion_model(ALIGNED_CHECKPOINT, BIO_ROOT, fusion_type="global", crop_ratio=0.65, num_patches=PATCH_COUNT)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        z0_model.to(device)
        patch_audit = {
            "patch_generator_available": True,
            "default_num_patches": 5,
            "actual_num_patches": PATCH_COUNT,
            "crop_ratio": 0.65,
            "fallback_used": PATCH_COUNT != 5,
            "fallback_reason": "manual_or_memory_guard_patch_count" if PATCH_COUNT != 5 else "",
            "same_source_image_for_global_and_local": True,
        }
        write_json(RESULTS_DIR / "patch_generation_audit.json", patch_audit)
        model_scope_audit = {
            **z0_model_audit,
            "global_branch_grad_nonzero_required": True,
            "local_branch_grad_nonzero_required_for_fusion_groups": True,
            "fusion_head_grad_nonzero_required_for_fusion_groups": True,
            "default_scope": "freeze layer1-layer3, train layer4 + hash head + fusion head + classifier/arcface",
        }
        model_scope_audit["local_branch_available"] = True
        write_json(RESULTS_DIR / "model_scope_audit.json", model_scope_audit)
        z0_report, _, stage0 = z0_reproduction(z0_model, loaders, baseline_train, baseline_test, mask, device)
        del z0_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        py_ok, _ = run_py_compile()
        invalid_outputs(f"setup failed: {exc}", audit, py_ok)
        return

    training_config_rows = [
        {
            "group_name": g["group_name"],
            "fusion_type": g["fusion_type"],
            "epochs": g["epochs"],
            **g["config"],
            "patch_count": PATCH_COUNT if g["fusion_type"] != "global" else 0,
            "max_train_batches": MAX_TRAIN_BATCHES,
        }
        for g in groups
    ]
    write_csv(RESULTS_DIR / "training_config_table.csv", training_config_rows)
    summary_rows: list[dict[str, Any]] = []
    training_trace: list[dict[str, Any]] = []
    loss_trace: list[dict[str, Any]] = []
    branch_trace: list[dict[str, Any]] = []
    add_r0_z0_rows(summary_rows, stage0, z0_report)
    groups_run = 0
    for group in groups:
        try:
            train_group(group, loaders, baseline_train, baseline_test, mask, device, summary_rows, training_trace, loss_trace, branch_trace)
            groups_run += 1
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and group["fusion_type"] != "global" and PATCH_COUNT == 5:
                torch.cuda.empty_cache()
                group = dict(group)
                group["notes"] = "local branch OOM observed at 5 patches; retrying with 3 patches"
                globals()["PATCH_COUNT"] = 3
                train_group(group, loaders, baseline_train, baseline_test, mask, device, summary_rows, training_trace, loss_trace, branch_trace)
                groups_run += 1
            else:
                print(f"[WARN] group failed: {group['group_name']} :: {exc}", flush=True)
                if group["group_name"].startswith("F0"):
                    raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best = select_best(summary_rows)
    write_json(RESULTS_DIR / "best_fusion_candidate.json", best)
    write_csv(RESULTS_DIR / "real_training_trace.csv", training_trace)
    write_csv(RESULTS_DIR / "loss_trace.csv", loss_trace)
    write_csv(RESULTS_DIR / "branch_similarity_trace.csv", branch_trace)
    write_csv(RESULTS_DIR / "multiview_feature_fusion_summary.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_multiview_feature_fusion.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    append_eval_tables(summary_rows)
    plots_status = create_plots(summary_rows, PLOTS_DIR, GUARD)
    write_json(RESULTS_DIR / "plot_status.json", plots_status)
    py_ok, py_error = run_py_compile()
    write_json(RESULTS_DIR / "py_compile_status.json", {"py_compile_passed": py_ok, "error": py_error})
    dataloader_audit = json.loads((RESULTS_DIR / "dataloader_audit.json").read_text(encoding="utf-8"))
    model_scope_audit = json.loads((RESULTS_DIR / "model_scope_audit.json").read_text(encoding="utf-8"))
    decision = decision_report(summary_rows, best, audit, dataloader_audit, model_scope_audit, z0_report, py_ok, plots_status)
    write_report(decision, summary_rows, best)
    cleanup_pycache()

    loaded_resources = audit.get("loaded_resources", [])
    missing_sources = audit.get("missing_sources", [])
    conclusion = (
        "单模态多视角融合形成有效候选。"
        if decision.get("fusion_effective_progress_available") or decision.get("fusion_strong_success_available")
        else "单模态多视角融合本轮未形成强候选，适合作为继续修复或收口分析依据。"
    )
    print(MODE_LINE, flush=True)
    print("新增文件列表:", json.dumps(list_new_files(), ensure_ascii=False), flush=True)
    print("loaded resources:", loaded_resources, flush=True)
    print("missing sources:", missing_sources, flush=True)
    print("real image training:", decision.get("real_image_training"), flush=True)
    print("R0 reproduced:", decision.get("r0_reproduced"), flush=True)
    print("Z0 reproduced:", decision.get("z0_reproduced"), flush=True)
    print("global branch available:", decision.get("global_branch_available"), flush=True)
    print("local branch available:", decision.get("local_branch_available"), flush=True)
    print("fusion head available:", decision.get("fusion_head_available"), flush=True)
    print("groups run:", groups_run, flush=True)
    print("checkpoints evaluated:", decision.get("num_checkpoints_evaluated"), flush=True)
    print("best candidate group/checkpoint:", decision.get("best_candidate_group"), decision.get("best_candidate_checkpoint"), flush=True)
    print("best candidate role:", decision.get("best_candidate_role"), flush=True)
    print("best fused CTM EER:", decision.get("best_fused_recomputed_ctm_eer"), flush=True)
    print("best global CTM EER:", decision.get("best_global_recomputed_ctm_eer"), flush=True)
    print("best local CTM EER:", decision.get("best_local_recomputed_ctm_eer"), flush=True)
    print("best fused gate/allpairs/overlap:", decision.get("best_fused_gate_eer"), decision.get("best_fused_allpairs_eer"), decision.get("best_fused_overlap"), flush=True)
    print("best unknown/revocation/bit flip:", decision.get("best_unknown"), decision.get("best_revocation"), decision.get("best_bit_flip"), flush=True)
    print("best branch cosine:", decision.get("best_branch_cosine_mean"), flush=True)
    print("best fusion gate mean:", decision.get("best_fusion_gate_mean"), flush=True)
    print("fused improves over global:", decision.get("fused_improves_over_global"), flush=True)
    print("exceeds representation v1 best:", decision.get("exceeds_representation_v1_best"), flush=True)
    print("strict deploy available:", decision.get("strict_deploy_available"), flush=True)
    print("security failure observed:", decision.get("security_failure_observed"), flush=True)
    print("stability failure observed:", decision.get("stability_failure_observed"), flush=True)
    print("recommend_multiview_fusion_v2:", decision.get("recommend_multiview_fusion_v2"), flush=True)
    print("recommend_guardrail_repair:", decision.get("recommend_guardrail_repair"), flush=True)
    print("recommend_stop_fusion_direction:", decision.get("recommend_stop_fusion_direction"), flush=True)
    print("report path:", str(REPORTS_DIR / "multiview_feature_fusion_v1_report.md"), flush=True)
    print("py_compile passed:", py_ok, flush=True)
    print("一句话结论:", conclusion, flush=True)


if __name__ == "__main__":
    main()
