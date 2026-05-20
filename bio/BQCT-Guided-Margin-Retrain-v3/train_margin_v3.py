from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from load_margin_v3_resources import (
    CHECKPOINTS_DIR,
    apply_freeze_mode,
    build_dataset_bundle,
    build_train_loader,
    freeze_batchnorm_and_dropout,
    get_last_load_info,
    load_model_from_checkpoint,
)
from margin_v3_losses import decorrelation_loss, prebinary_margin_loss, zero_like_loss


LOSS_FIELDS = [
    "loss_total",
    "loss_original",
    "loss_cls",
    "loss_quant",
    "loss_balance",
    "loss_prebinary_margin",
    "loss_decorr",
]


def _save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    group_cfg: dict[str, Any],
    checkpoint_num_classes: int,
    global_step: int,
    loss_row: dict[str, Any] | None,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "checkpoint_num_classes": int(checkpoint_num_classes),
            "group_config": dict(group_cfg),
            "global_step": int(global_step),
            "loss_row": dict(loss_row or {}),
            "stage": "BQCT-Guided-Margin-Retrain-v3",
        },
        Path(path),
    )


def _checkpoint_meta(report: dict[str, Any], checkpoint_tag: str, checkpoint_path: str, loss_row: dict[str, Any] | None) -> dict[str, Any]:
    group_cfg = report.get("group_config", {})
    batch_idx = int(str(checkpoint_tag).replace("batch", "")) if str(checkpoint_tag).startswith("batch") else int(report.get("train_batches_run", 0))
    out = {
        "group_name": report["group_name"],
        "checkpoint_tag": str(checkpoint_tag),
        "batch_idx": int(batch_idx),
        "checkpoint_path": str(checkpoint_path),
        "loss_config": group_cfg.get("loss_config", ""),
        "lr": group_cfg.get("lr", ""),
        "margin": group_cfg.get("margin", ""),
        "lambda_margin": group_cfg.get("lambda_margin", ""),
        "lambda_decorr": group_cfg.get("lambda_decorr", ""),
        "seed": group_cfg.get("seed", ""),
        "freeze_bn": bool(group_cfg.get("freeze_bn", True)),
        "bn_eval_mode": bool(group_cfg.get("bn_eval_mode", True)),
        "notes": report.get("notes", ""),
    }
    for field in LOSS_FIELDS:
        out[field] = None if loss_row is None else loss_row.get(field)
    return out


def run_training_group(
    group_cfg: dict[str, Any],
    config: dict[str, Any],
    *,
    selected_indices=None,
) -> dict[str, Any]:
    device = torch.device(config["runtime"]["device"])
    group_name = str(group_cfg["group_name"])

    model, criterion, checkpoint_num_classes = load_model_from_checkpoint(config["inputs"]["aligned_checkpoint"]["path"], device=device)
    load_info = get_last_load_info()
    freeze_info = apply_freeze_mode(
        model,
        freeze_mode=str(group_cfg.get("freeze_mode", "none")),
        bn_eval_mode=bool(group_cfg.get("bn_eval_mode", True)),
        bn_affine_trainable=bool(group_cfg.get("bn_affine_trainable", False)),
    )
    bundle = build_dataset_bundle(checkpoint_num_classes=checkpoint_num_classes)
    train_loader = build_train_loader(bundle.train_dataset, group_cfg)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(group_cfg["lr"]),
        weight_decay=float(group_cfg.get("weight_decay", 1e-5)),
    )

    save_batches = sorted({int(item) for item in group_cfg.get("save_batches", []) if int(item) > 0})
    saved_paths = {f"batch{batch_idx}": str(CHECKPOINTS_DIR / f"{group_name}_batch{batch_idx}.pth") for batch_idx in save_batches}
    saved_paths["last"] = str(CHECKPOINTS_DIR / f"{group_name}_last.pth")
    curve_rows: list[dict[str, Any]] = []
    checkpoint_loss_rows: dict[str, dict[str, Any]] = {}
    saved_checkpoint_paths: dict[str, str] = {}

    report = {
        "group_name": group_name,
        "group_config": dict(group_cfg),
        "training_status": "success",
        "failure_reason": "",
        "checkpoint_source": config["inputs"]["aligned_checkpoint"]["path"],
        "aligned_loader_name": load_info.get("loader_name"),
        "model_class": load_info.get("model_class"),
        "train_batches_run": 0,
        "saved_checkpoint_paths": saved_checkpoint_paths,
        "curve_rows": curve_rows,
        "notes": "V3 exact V2_B-family margin+decorr stability confirmation from aligned checkpoint",
        **freeze_info,
    }

    print(
        f"\n[group] {group_name} seed={group_cfg.get('seed')} lr={group_cfg['lr']} "
        f"loss_config={group_cfg.get('loss_config')} margin={group_cfg.get('margin')} "
        f"lambda_margin={group_cfg.get('lambda_margin')} lambda_decorr={group_cfg.get('lambda_decorr')}",
        flush=True,
    )

    global_step = 0
    last_loss_row: dict[str, Any] | None = None
    max_batches = int(group_cfg.get("max_batches", 20))
    model.train()
    sampler = getattr(train_loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(1)

    for batch_index, (images, labels, user_ids, paths) in enumerate(train_loader, start=1):
        _ = user_ids, paths
        if global_step >= max_batches:
            break
        if bool(group_cfg.get("bn_eval_mode", True)):
            freeze_batchnorm_and_dropout(model, affine_trainable=bool(group_cfg.get("bn_affine_trainable", False)))
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images, beta=float(group_cfg.get("beta", 1.0)))
        loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_b"], outputs["logits"], labels)
        loss_prebinary = (
            prebinary_margin_loss(outputs["z"], float(group_cfg.get("margin", 0.10)))
            if float(group_cfg.get("lambda_margin", 0.0)) > 0.0
            else zero_like_loss(outputs["z"])
        )
        loss_decorr = (
            decorrelation_loss(outputs["z"], beta=float(group_cfg.get("beta", 1.0)))
            if float(group_cfg.get("lambda_decorr", 0.0)) > 0.0
            else zero_like_loss(outputs["z"])
        )
        total_loss = (
            loss_original
            + float(group_cfg.get("lambda_margin", 0.0)) * loss_prebinary
            + float(group_cfg.get("lambda_decorr", 0.0)) * loss_decorr
        )
        if not torch.isfinite(total_loss):
            report["training_status"] = "failed_nan"
            report["failure_reason"] = f"non-finite loss at batch {batch_index}"
            break
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(group_cfg.get("grad_clip_norm", 1.0)))
        optimizer.step()
        global_step += 1
        report["train_batches_run"] = int(global_step)
        last_loss_row = {
            "group_name": group_name,
            "batch_idx": int(global_step),
            "epoch": 1,
            "batch_index": int(batch_index),
            "beta": float(group_cfg.get("beta", 1.0)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "loss_total": float(total_loss.detach().cpu().item()),
            "loss_original": float(loss_original.detach().cpu().item()),
            "loss_cls": float(loss_cls.detach().cpu().item()),
            "loss_quant": float(loss_quant.detach().cpu().item()),
            "loss_balance": float(loss_balance.detach().cpu().item()),
            "loss_prebinary_margin": float(loss_prebinary.detach().cpu().item()),
            "loss_decorr": float(loss_decorr.detach().cpu().item()),
        }
        curve_rows.append(last_loss_row)
        print(
            f"{group_name} batch={global_step} "
            f"loss_total={last_loss_row['loss_total']:.6f} original={last_loss_row['loss_original']:.6f} "
            f"cls={last_loss_row['loss_cls']:.6f} quant={last_loss_row['loss_quant']:.6f} "
            f"balance={last_loss_row['loss_balance']:.6f} pre_margin={last_loss_row['loss_prebinary_margin']:.6f} "
            f"decorr={last_loss_row['loss_decorr']:.6f}",
            flush=True,
        )
        if global_step in save_batches:
            tag = f"batch{global_step}"
            _save_checkpoint(
                saved_paths[tag],
                model=model,
                optimizer=optimizer,
                group_cfg=group_cfg,
                checkpoint_num_classes=checkpoint_num_classes,
                global_step=global_step,
                loss_row=last_loss_row,
            )
            saved_checkpoint_paths[tag] = saved_paths[tag]
            checkpoint_loss_rows[tag] = dict(last_loss_row)

    if global_step > 0:
        _save_checkpoint(
            saved_paths["last"],
            model=model,
            optimizer=optimizer,
            group_cfg=group_cfg,
            checkpoint_num_classes=checkpoint_num_classes,
            global_step=global_step,
            loss_row=last_loss_row,
        )
        saved_checkpoint_paths["last"] = saved_paths["last"]
        if last_loss_row is not None:
            checkpoint_loss_rows["last"] = dict(last_loss_row)
    else:
        report["training_status"] = "failed_no_batches" if report["training_status"] == "success" else report["training_status"]

    checkpoint_entries = [
        _checkpoint_meta(report, tag, path, checkpoint_loss_rows.get(tag))
        for tag, path in sorted(saved_checkpoint_paths.items(), key=lambda item: (item[0] == "last", item[0]))
    ]
    report["checkpoint_entries"] = checkpoint_entries
    return report
