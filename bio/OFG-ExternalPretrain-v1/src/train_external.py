from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .datahub_loader import make_loader
from .model_loader import freeze_for_stage, loader_mode_for_group, optimizer_for_stage, set_bn_eval


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def hash_losses(soft_binary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    binary_loss = torch.mean((torch.abs(soft_binary) - 1.0) ** 2)
    balance_loss = torch.mean(torch.mean(soft_binary, dim=0) ** 2)
    return binary_loss, balance_loss


def unpack_batch(batch: Any, mode: str, device: torch.device):
    if mode == "rgb":
        images, labels, metas = batch
        priors = None
    else:
        images, ori_sin, ori_cos, quality, labels, metas = batch
        priors = torch.cat([ori_sin, ori_cos, quality], dim=1)
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    priors = priors.to(device, non_blocking=True) if priors is not None else None
    return images, priors, labels, metas


def run_eval(model: nn.Module, loader, mode: str, config: dict[str, Any], device: torch.device, criterion: nn.Module, max_batches: int) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "cls": 0.0, "binary": 0.0, "balance": 0.0, "acc": 0.0, "num": 0.0}
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader, start=1):
            if max_batches > 0 and batch_idx > max_batches:
                break
            images, priors, labels, _metas = unpack_batch(batch, mode, device)
            _z, soft_binary, logits, _diag = model(images, priors, beta=1.0)
            loss_cls = criterion(logits, labels)
            loss_binary, loss_balance = hash_losses(soft_binary)
            loss = loss_cls + float(config["lambda_binary"]) * loss_binary + float(config["lambda_balance"]) * loss_balance
            pred = logits.argmax(dim=1)
            acc = (pred == labels).float().mean()
            bs = int(labels.numel())
            totals["loss"] += float(loss.detach().cpu()) * bs
            totals["cls"] += float(loss_cls.detach().cpu()) * bs
            totals["binary"] += float(loss_binary.detach().cpu()) * bs
            totals["balance"] += float(loss_balance.detach().cpu()) * bs
            totals["acc"] += float(acc.detach().cpu()) * bs
            totals["num"] += bs
    n = max(1.0, totals["num"])
    return {
        "val_loss": totals["loss"] / n,
        "val_loss_cls": totals["cls"] / n,
        "val_loss_binary": totals["binary"] / n,
        "val_loss_balance": totals["balance"] / n,
        "val_acc": totals["acc"] / n,
        "val_samples": totals["num"],
    }


def train_external_pretrain(
    group: str,
    model: nn.Module,
    config: dict[str, Any],
    external_label_map: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    mode = loader_mode_for_group(group)
    train_loader = make_loader(
        config["external_train_manifest"],
        external_label_map,
        int(config["batch_size"]),
        int(config.get("num_workers", 0)),
        mode,
        shuffle=True,
        require_label=True,
    )
    val_loader = make_loader(
        config["external_val_manifest"],
        external_label_map,
        int(config["eval_batch_size"]),
        int(config.get("num_workers", 0)),
        mode,
        shuffle=False,
        require_label=True,
    )
    freeze_info = freeze_for_stage(model, group, "external_pretrain", config)
    optimizer = optimizer_for_stage(model, group, "external_pretrain", config)
    criterion = nn.CrossEntropyLoss()
    curves: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    max_train_batches = int(config.get("max_external_train_batches", 0) or 0)
    max_val_batches = int(config.get("max_external_val_batches", 0) or 0)
    for epoch in range(1, int(config["external_epochs"]) + 1):
        model.train()
        if bool(config.get("freeze_bn", True)):
            set_bn_eval(model)
        totals = {"loss": 0.0, "cls": 0.0, "binary": 0.0, "balance": 0.0, "acc": 0.0, "num": 0.0}
        for batch_idx, batch in enumerate(train_loader, start=1):
            if max_train_batches > 0 and batch_idx > max_train_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            images, priors, labels, _metas = unpack_batch(batch, mode, device)
            _z, soft_binary, logits, _diag = model(images, priors, beta=1.0)
            loss_cls = criterion(logits, labels)
            loss_binary, loss_balance = hash_losses(soft_binary)
            loss = loss_cls + float(config["lambda_binary"]) * loss_binary + float(config["lambda_balance"]) * loss_balance
            loss.backward()
            grad_clip = float(config.get("grad_clip_norm", 0) or 0)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
            optimizer.step()
            with torch.no_grad():
                pred = logits.argmax(dim=1)
                acc = (pred == labels).float().mean()
            bs = int(labels.numel())
            totals["loss"] += float(loss.detach().cpu()) * bs
            totals["cls"] += float(loss_cls.detach().cpu()) * bs
            totals["binary"] += float(loss_binary.detach().cpu()) * bs
            totals["balance"] += float(loss_balance.detach().cpu()) * bs
            totals["acc"] += float(acc.detach().cpu()) * bs
            totals["num"] += bs
        n = max(1.0, totals["num"])
        val = run_eval(model, val_loader, mode, config, device, criterion, max_val_batches)
        tag = f"external_epoch{epoch:03d}"
        ckpt_path = Path(config["experiment_root"]) / "checkpoints" / "external_pretrain" / group / f"{tag}.pth"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "group": group,
            "epoch": epoch,
            "checkpoint_tag": tag,
            "checkpoint_path": str(ckpt_path),
            "loss": totals["loss"] / n,
            "loss_cls": totals["cls"] / n,
            "loss_binary": totals["binary"] / n,
            "loss_balance": totals["balance"] / n,
            "train_acc": totals["acc"] / n,
            "samples_seen": int(totals["num"]),
            **val,
            **freeze_info,
        }
        torch.save(
            {
                "group": group,
                "stage": "external_pretrain",
                "epoch": epoch,
                "checkpoint_tag": tag,
                "model_state_dict": model.state_dict(),
                "config": config,
                "external_label_map": external_label_map,
                "training_curve_row": row,
            },
            ckpt_path,
        )
        if best is None or float(row["val_loss"]) < float(best["val_loss"]):
            best = dict(row)
        curves.append(row)
        append_csv(
            Path(config["experiment_root"]) / "results" / "training_curves_external.csv",
            row,
            [
                "group",
                "epoch",
                "checkpoint_tag",
                "checkpoint_path",
                "loss",
                "loss_cls",
                "loss_binary",
                "loss_balance",
                "train_acc",
                "samples_seen",
                "val_loss",
                "val_loss_cls",
                "val_loss_binary",
                "val_loss_balance",
                "val_acc",
                "val_samples",
                "trainable_parameters",
                "total_parameters",
                "freeze_bn",
                "freeze_layer1_to_layer3",
            ],
        )
    assert best is not None
    best_path = Path(best["checkpoint_path"])
    best_copy = best_path.parent / "best_external.pth"
    shutil.copy2(best_path, best_copy)
    best["best_checkpoint_path"] = str(best_copy)
    return {"curves": curves, "best": best, "best_checkpoint_path": best_copy}
