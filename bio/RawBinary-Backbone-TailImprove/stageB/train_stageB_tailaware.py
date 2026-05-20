from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_adapter import build_dataset_bundle, build_sequential_loader
from model_loader import build_model_from_checkpoint
from pair_sampler import IdentityBatchSampler, build_batch_triplets
from safety_utils import CHECKPOINTS_DIR
from tail_losses import compute_tail_losses


def linear_beta(epoch: int, epochs: int, start: float, end: float) -> float:
    if epochs <= 1:
        return float(end)
    ratio = float(epoch - 1) / float(max(1, epochs - 1))
    return float(start + (end - start) * ratio)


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


def _compute_group_total_loss(original_loss: torch.Tensor, tail_losses: dict[str, torch.Tensor], group_cfg: dict[str, Any]) -> torch.Tensor:
    return (
        original_loss
        + float(group_cfg["w_genuine"]) * tail_losses["loss_genuine"]
        + float(group_cfg["w_rank"]) * tail_losses["loss_rank"]
        + float(group_cfg["w_imp"]) * tail_losses["loss_imp"]
        + float(group_cfg["w_near_zero"]) * tail_losses["loss_near_zero"]
    )


def _evaluate_val_loss(model, criterion, loader: DataLoader, group_cfg: dict[str, Any], device: torch.device) -> float:
    model.eval()
    total_values: list[float] = []
    with torch.no_grad():
        for batch_index, (images, labels, user_ids, paths) in enumerate(loader, start=1):
            _ = paths
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images, beta=float(group_cfg["current_beta"]))
            loss_original, _, _, _ = criterion(outputs["soft_b"], outputs["logits"], labels)
            triplets = build_batch_triplets(
                [str(item) for item in user_ids],
                hard_negative_pool=None,
                hard_negative_enabled=False,
                hard_negative_prob=0.0,
                seed=int(group_cfg["seed"]) + batch_index,
            )
            tail = compute_tail_losses(
                outputs["z"],
                outputs["soft_b"],
                triplets,
                margin_rank=float(group_cfg["margin_rank"]),
                margin_imp=float(group_cfg["margin_imp"]),
                margin_q=float(group_cfg["margin_q"]),
            )
            total_loss = _compute_group_total_loss(loss_original, tail, group_cfg)
            if not torch.isfinite(total_loss):
                return math.inf
            total_values.append(float(total_loss.item()))
            if batch_index >= int(group_cfg["max_val_batches"]):
                break
    return float(np.mean(total_values)) if total_values else math.inf


def run_training_group(group_cfg: dict[str, Any], config: dict[str, Any], hard_negative_pool: dict[str, list[str]] | None) -> dict[str, Any]:
    device = torch.device(config["runtime"]["device"])
    checkpoint_path = config["input_paths"]["likely_main_checkpoint"]
    model, criterion, checkpoint_num_classes = build_model_from_checkpoint(checkpoint_path, device=device, pretrained=False)
    bundle = build_dataset_bundle(
        checkpoint_num_classes=checkpoint_num_classes,
        val_per_user=int(config["runtime"]["val_per_user"]),
    )
    train_loader = _make_train_loader(bundle, group_cfg, hard_negative_pool)
    val_loader = build_sequential_loader(bundle.val_dataset, batch_size=int(group_cfg["eval_batch_size"]), num_workers=int(group_cfg["num_workers"]))

    optimizer_name = str(group_cfg.get("optimizer", "adam")).lower()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(group_cfg["lr"]), weight_decay=float(group_cfg["weight_decay"]))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=float(group_cfg["lr"]), weight_decay=float(group_cfg["weight_decay"]))

    group_report = {
        "group_name": str(group_cfg["group_name"]),
        "group_config": dict(group_cfg),
        "training_status": "success",
        "failure_reason": "",
        "checkpoint_loaded": True,
        "checkpoint_source": str(checkpoint_path),
        "best_val_total_loss": None,
        "epochs_ran": 0,
        "train_batches_run": 0,
        "best_checkpoint_path": str(Path(CHECKPOINTS_DIR) / f"{group_cfg['group_name']}_best_val.pth"),
        "last_checkpoint_path": str(Path(CHECKPOINTS_DIR) / f"{group_cfg['group_name']}_last.pth"),
        "selected_checkpoint_path": None,
        "notes": "",
    }
    curve_rows: list[dict[str, Any]] = []

    best_val = math.inf
    for epoch in range(1, int(group_cfg["epochs"]) + 1):
        model.train()
        beta = linear_beta(epoch, int(group_cfg["epochs"]), float(config["runtime"]["beta_start"]), float(config["runtime"]["beta_end"]))
        group_cfg["current_beta"] = beta
        sampler = getattr(train_loader, "batch_sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        for batch_index, (images, labels, user_ids, paths) in enumerate(train_loader, start=1):
            _ = paths
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images, beta=beta)
            loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_b"], outputs["logits"], labels)
            triplets = build_batch_triplets(
                [str(item) for item in user_ids],
                hard_negative_pool=hard_negative_pool,
                hard_negative_enabled=bool(group_cfg.get("hard_negative_enabled", False)),
                hard_negative_prob=float(group_cfg.get("hard_negative_prob", 0.0)),
                seed=int(group_cfg["seed"]) + epoch * 1000 + batch_index,
            )
            tail = compute_tail_losses(
                outputs["z"],
                outputs["soft_b"],
                triplets,
                margin_rank=float(group_cfg["margin_rank"]),
                margin_imp=float(group_cfg["margin_imp"]),
                margin_q=float(group_cfg["margin_q"]),
            )
            total_loss = _compute_group_total_loss(loss_original, tail, group_cfg)

            if not torch.isfinite(total_loss):
                group_report["training_status"] = "failed_nan"
                group_report["failure_reason"] = f"non-finite loss at epoch={epoch}, batch={batch_index}"
                break

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(group_cfg["grad_clip_norm"]))
            optimizer.step()

            group_report["train_batches_run"] += 1
            curve_rows.append(
                {
                    "group_name": str(group_cfg["group_name"]),
                    "epoch": int(epoch),
                    "batch_index": int(batch_index),
                    "loss_total": float(total_loss.item()),
                    "loss_original": float(loss_original.item()),
                    "loss_cls": float(loss_cls.item()),
                    "loss_quant": float(loss_quant.item()),
                    "loss_balance": float(loss_balance.item()),
                    "loss_genuine": float(tail["loss_genuine"].item()),
                    "loss_imp": float(tail["loss_imp"].item()),
                    "loss_rank": float(tail["loss_rank"].item()),
                    "loss_near_zero": float(tail["loss_near_zero"].item()),
                    "d_ap_mean": float(tail["d_ap_mean"].item()),
                    "d_an_mean": float(tail["d_an_mean"].item()),
                    "beta": float(beta),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "num_pairs": int(triplets["num_pairs"]),
                    "num_triplets": int(triplets["num_triplets"]),
                    "num_positive_pairs": int(triplets["num_positive_pairs"]),
                    "num_negative_pairs": int(triplets["num_negative_pairs"]),
                    "num_users_seen": int(triplets["num_users_seen"]),
                    "sampler_status": str(triplets["sampler_status"]),
                    "hard_negative_fraction": float(np.mean(triplets["hard_negative_flags"])) if int(triplets["hard_negative_flags"].size) else 0.0,
                }
            )

        if group_report["training_status"] != "success":
            break

        val_total = _evaluate_val_loss(model, criterion, val_loader, group_cfg, device)
        group_report["epochs_ran"] = int(epoch)
        if not math.isfinite(val_total):
            group_report["training_status"] = "failed_unstable"
            group_report["failure_reason"] = f"validation loss became non-finite at epoch={epoch}"
            break
        if val_total < best_val:
            best_val = float(val_total)
            group_report["best_val_total_loss"] = best_val
            torch.save(
                {
                    "group_name": str(group_cfg["group_name"]),
                    "epoch": int(epoch),
                    "best_val_total_loss": best_val,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "checkpoint_num_classes": checkpoint_num_classes,
                    "group_config": dict(group_cfg),
                },
                Path(group_report["best_checkpoint_path"]),
            )

        torch.save(
            {
                "group_name": str(group_cfg["group_name"]),
                "epoch": int(epoch),
                "best_val_total_loss": best_val,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "checkpoint_num_classes": checkpoint_num_classes,
                "group_config": dict(group_cfg),
            },
            Path(group_report["last_checkpoint_path"]),
        )

    if group_report["training_status"] == "success":
        best_path = Path(group_report["best_checkpoint_path"])
        last_path = Path(group_report["last_checkpoint_path"])
        group_report["selected_checkpoint_path"] = str(best_path if best_path.exists() else last_path)
        if group_report["best_val_total_loss"] is None:
            group_report["notes"] = "best_val unavailable, fallback to last checkpoint"
    else:
        last_path = Path(group_report["last_checkpoint_path"])
        group_report["selected_checkpoint_path"] = str(last_path) if last_path.exists() else None
    group_report["curve_rows"] = curve_rows
    return group_report
