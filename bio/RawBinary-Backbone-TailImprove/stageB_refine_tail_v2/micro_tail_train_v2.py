from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from d4_selected_preservation import compute_d4_selected_losses
from dataset_adapter import build_dataset_bundle
from model_loader import (
    apply_freeze_mode,
    build_model_from_checkpoint,
    build_teacher_from_checkpoint,
    freeze_batchnorm_and_dropout,
    get_last_load_info,
)
from pair_sampler import IdentityBatchSampler, build_batch_triplets
from safety_utils import CHECKPOINTS_DIR
from tail_losses_light import compute_tail_losses


def _make_train_loader(bundle, group_cfg: dict[str, Any], hard_negative_pool: dict[str, list[str]] | None) -> DataLoader:
    sampler = IdentityBatchSampler(
        bundle.train_dataset.labels,
        bundle.train_dataset.user_ids,
        users_per_batch=int(group_cfg["users_per_batch"]),
        samples_per_user=int(group_cfg["samples_per_user"]),
        num_batches=int(group_cfg["max_batches_per_epoch"]),
        seed=int(group_cfg["seed"]),
        hard_negative_pool=hard_negative_pool if bool(group_cfg.get("hard_negative_enabled", False)) else None,
        hard_negative_prob=float(group_cfg.get("hard_negative_prob", 0.0)),
    )
    return DataLoader(bundle.train_dataset, batch_sampler=sampler, num_workers=int(group_cfg["num_workers"]))


def _compose_total_loss(
    *,
    original_loss: torch.Tensor,
    tail_losses: dict[str, torch.Tensor],
    d4_losses: dict[str, torch.Tensor],
    group_cfg: dict[str, Any],
) -> torch.Tensor:
    return (
        original_loss
        + float(group_cfg.get("w_genuine", 0.0)) * tail_losses["loss_genuine"]
        + float(group_cfg.get("w_rank", 0.0)) * tail_losses["loss_rank"]
        + float(group_cfg.get("w_imp", 0.0)) * tail_losses["loss_imp"]
        + float(group_cfg.get("w_d4_mse", 0.0)) * d4_losses["loss_d4_mse"]
        + float(group_cfg.get("w_d4_sign", 0.0)) * d4_losses["loss_d4_sign"]
        + float(group_cfg.get("w_high_conf_sign", 0.0)) * d4_losses["loss_high_conf_sign"]
    )


def _save_checkpoint(path: str | Path, *, model, optimizer, group_cfg: dict[str, Any], checkpoint_num_classes: int, epoch: int, global_step: int) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "checkpoint_num_classes": int(checkpoint_num_classes),
            "group_config": dict(group_cfg),
            "epoch": int(epoch),
            "global_step": int(global_step),
        },
        Path(path),
    )


def run_training_group(
    group_cfg: dict[str, Any],
    config: dict[str, Any],
    hard_negative_pool: dict[str, list[str]] | None,
    *,
    selected_mask: np.ndarray,
    selected_mask_meta: dict[str, Any],
) -> dict[str, Any]:
    device = torch.device(config["runtime"]["device"])
    checkpoint_path = group_cfg.get("init_checkpoint_path")
    if checkpoint_path is None:
        checkpoint_path = config.get("input_paths", {}).get("tail_init_checkpoint")
    if checkpoint_path is None:
        raise KeyError("tail_init_checkpoint")
    checkpoint_path = str(checkpoint_path)
    teacher_checkpoint = str(group_cfg.get("teacher_checkpoint_path", checkpoint_path))
    model, criterion, checkpoint_num_classes = build_model_from_checkpoint(checkpoint_path, device=device, pretrained=False)
    student_load_info = get_last_load_info()
    teacher, _ = build_teacher_from_checkpoint(teacher_checkpoint, device=device, pretrained=False)
    teacher_load_info = get_last_load_info()
    freeze_info = apply_freeze_mode(
        model,
        freeze_mode=str(group_cfg.get("freeze_mode", "none")),
        bn_eval_mode=bool(group_cfg.get("bn_eval_mode", False)),
        bn_affine_trainable=bool(group_cfg.get("bn_affine_trainable", False)),
    )

    bundle = build_dataset_bundle(
        checkpoint_num_classes=checkpoint_num_classes,
        val_per_user=int(config["runtime"]["val_per_user"]),
    )
    train_loader = _make_train_loader(bundle, group_cfg, hard_negative_pool)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(group_cfg["lr"]),
        weight_decay=float(group_cfg["weight_decay"]),
    )

    group_name = str(group_cfg["group_name"])
    save_batches = sorted({int(item) for item in group_cfg.get("save_batches", []) if int(item) > 0})
    saved_paths = {f"batch{batch_idx}": str(Path(CHECKPOINTS_DIR) / f"{group_name}_batch{batch_idx}.pth") for batch_idx in save_batches}
    saved_paths["last"] = str(Path(CHECKPOINTS_DIR) / f"{group_name}_last.pth")
    selected_mask_tensor = torch.as_tensor(np.asarray(selected_mask, dtype=np.uint8), device=device, dtype=torch.bool)
    group_report = {
        "group_name": group_name,
        "group_config": dict(group_cfg),
        "training_status": "success",
        "failure_reason": "",
        "checkpoint_loaded": True,
        "checkpoint_source": str(checkpoint_path),
        "teacher_checkpoint_source": str(teacher_checkpoint),
        "aligned_loader_name": student_load_info.get("loader_name"),
        "teacher_loader_name": teacher_load_info.get("loader_name"),
        "model_class": student_load_info.get("model_class"),
        "original_loss_source": str(group_cfg.get("original_loss_source", "stageB_wrapper")),
        "epochs_ran": 0,
        "train_batches_run": 0,
        "saved_checkpoint_paths": {},
        "selected_checkpoint_tag": "last",
        "selected_checkpoint_path": saved_paths["last"],
        "notes": "stageB_refine_tail_v2 ultra-light tail refine; prebinary export only",
        "init_checkpoint_path": str(checkpoint_path),
        "d4_selected_mask_meta": dict(selected_mask_meta),
        **freeze_info,
    }
    curve_rows: list[dict[str, Any]] = []

    global_step = 0
    for epoch in range(1, int(group_cfg["epochs"]) + 1):
        model.train()
        if bool(group_cfg.get("bn_eval_mode", False)):
            freeze_batchnorm_and_dropout(model, affine_trainable=bool(group_cfg.get("bn_affine_trainable", False)))
        sampler = getattr(train_loader, "batch_sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        for batch_index, (images, labels, user_ids, paths) in enumerate(train_loader, start=1):
            _ = paths
            if global_step >= int(group_cfg["max_total_batches"]):
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if bool(group_cfg.get("bn_eval_mode", False)):
                freeze_batchnorm_and_dropout(model, affine_trainable=bool(group_cfg.get("bn_affine_trainable", False)))
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                teacher_outputs = teacher(images, beta=float(group_cfg["beta"]))
            outputs = model(images, beta=float(group_cfg["beta"]))
            loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_b"], outputs["logits"], labels)
            triplets = build_batch_triplets(
                [str(item) for item in user_ids],
                hard_negative_pool=hard_negative_pool,
                hard_negative_enabled=bool(group_cfg.get("hard_negative_enabled", False)),
                hard_negative_prob=float(group_cfg.get("hard_negative_prob", 0.0)),
                seed=int(group_cfg["seed"]) + epoch * 1000 + batch_index,
            )
            tail_losses = compute_tail_losses(
                outputs["soft_b"],
                triplets,
                margin_rank=float(group_cfg["margin_rank"]),
                margin_imp=float(group_cfg["margin_imp"]),
            )
            d4_losses = compute_d4_selected_losses(
                outputs["z"],
                teacher_outputs["z"],
                selected_mask_tensor,
                high_conf_threshold=float(group_cfg["high_conf_threshold"]),
                sign_margin=float(group_cfg["sign_margin"]),
            )
            total_loss = _compose_total_loss(
                original_loss=loss_original,
                tail_losses=tail_losses,
                d4_losses=d4_losses,
                group_cfg=group_cfg,
            )
            if not torch.isfinite(total_loss):
                group_report["training_status"] = "failed_nan"
                group_report["failure_reason"] = f"non-finite loss at epoch={epoch}, batch={batch_index}"
                break
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(group_cfg["grad_clip_norm"]))
            optimizer.step()

            global_step += 1
            group_report["train_batches_run"] = int(global_step)
            curve_rows.append(
                {
                    "group_name": group_name,
                    "epoch": int(epoch),
                    "batch_index": int(batch_index),
                    "global_step": int(global_step),
                    "loss_total": float(total_loss.item()),
                    "loss_original": float(loss_original.item()),
                    "loss_cls": float(loss_cls.item()),
                    "loss_quant": float(loss_quant.item()),
                    "loss_balance": float(loss_balance.item()),
                    "loss_d4_mse": float(d4_losses["loss_d4_mse"].item()),
                    "loss_d4_sign": float(d4_losses["loss_d4_sign"].item()),
                    "loss_high_conf_sign": float(d4_losses["loss_high_conf_sign"].item()),
                    "loss_genuine": float(tail_losses["loss_genuine"].item()),
                    "loss_imp": float(tail_losses["loss_imp"].item()),
                    "loss_rank": float(tail_losses["loss_rank"].item()),
                    "d_ap_mean": float(tail_losses["d_ap_mean"].item()),
                    "d_an_mean": float(tail_losses["d_an_mean"].item()),
                    "beta": float(group_cfg["beta"]),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "num_pairs": int(triplets["num_pairs"]),
                    "num_triplets": int(triplets["num_triplets"]),
                    "num_positive_pairs": int(triplets["num_positive_pairs"]),
                    "num_negative_pairs": int(triplets["num_negative_pairs"]),
                    "num_users_seen": int(triplets["num_users_seen"]),
                    "sampler_status": str(triplets["sampler_status"]),
                    "hard_negative_fraction": float(np.mean(triplets["hard_negative_flags"])) if int(triplets["hard_negative_flags"].size) else 0.0,
                    "freeze_mode": str(group_cfg.get("freeze_mode", "none")),
                    "bn_eval_mode": bool(group_cfg.get("bn_eval_mode", False)),
                    "freeze_bn": bool(group_cfg.get("freeze_bn", False)),
                    "bn_affine_trainable": bool(group_cfg.get("bn_affine_trainable", False)),
                    "hard_negative_enabled": bool(group_cfg.get("hard_negative_enabled", False)),
                }
            )
            if global_step in save_batches:
                key = f"batch{global_step}"
                _save_checkpoint(
                    saved_paths[key],
                    model=model,
                    optimizer=optimizer,
                    group_cfg=group_cfg,
                    checkpoint_num_classes=checkpoint_num_classes,
                    epoch=epoch,
                    global_step=global_step,
                )
                group_report["saved_checkpoint_paths"][key] = saved_paths[key]

        group_report["epochs_ran"] = int(epoch)
        if group_report["training_status"] != "success":
            break
        if global_step >= int(group_cfg["max_total_batches"]):
            break

    if global_step > 0:
        _save_checkpoint(
            saved_paths["last"],
            model=model,
            optimizer=optimizer,
            group_cfg=group_cfg,
            checkpoint_num_classes=checkpoint_num_classes,
            epoch=int(group_report["epochs_ran"]),
            global_step=int(global_step),
        )
        group_report["saved_checkpoint_paths"]["last"] = saved_paths["last"]
    else:
        group_report["selected_checkpoint_path"] = None

    group_report["saved_checkpoint_tags"] = sorted(group_report["saved_checkpoint_paths"].keys())
    group_report["curve_rows"] = curve_rows
    return group_report
