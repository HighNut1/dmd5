from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .datahub_loader import make_loader
from .model_loader import freeze_for_clean_ablation, optimizer_for


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def set_bn_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def hash_losses(soft_binary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    binary_loss = torch.mean((torch.abs(soft_binary) - 1.0) ** 2)
    balance_loss = torch.mean(torch.mean(soft_binary, dim=0) ** 2)
    return binary_loss, balance_loss


def train_group(
    group: str,
    model: nn.Module,
    config: dict[str, Any],
    label_map: dict[str, int],
    device: torch.device,
) -> list[dict[str, Any]]:
    if group == "G0_R0_replay":
        return []
    mode = "rgb" if group == "G1_RGB_train_control" else "ofg"
    loader = make_loader(
        config["train_manifest"],
        label_map,
        int(config["batch_size"]),
        int(config.get("num_workers", 0)),
        mode,
        shuffle=True,
        require_label=True,
    )
    freeze_info = freeze_for_clean_ablation(model, group, config)
    optimizer = optimizer_for(model, group, config)
    criterion = nn.CrossEntropyLoss()
    curves: list[dict[str, Any]] = []
    max_batches = int(config.get("max_train_batches", 0) or 0)
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        if bool(config.get("freeze_bn", True)):
            set_bn_eval(model)
        totals = {"loss": 0.0, "cls": 0.0, "binary": 0.0, "balance": 0.0, "acc": 0.0, "num": 0}
        for batch_idx, batch in enumerate(loader, start=1):
            if max_batches > 0 and batch_idx > max_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            if mode == "rgb":
                images, labels, _meta = batch
                priors = None
            else:
                images, ori_sin, ori_cos, quality, _foreground, labels, _meta = batch
                priors = torch.cat([ori_sin, ori_cos, quality], dim=1)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            priors = priors.to(device, non_blocking=True) if priors is not None else None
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
        n = max(1, int(totals["num"]))
        row = {
            "group": group,
            "epoch": epoch,
            "checkpoint_tag": f"epoch{epoch:03d}",
            "loss": totals["loss"] / n,
            "loss_cls": totals["cls"] / n,
            "loss_binary": totals["binary"] / n,
            "loss_balance": totals["balance"] / n,
            "train_acc": totals["acc"] / n,
            "samples_seen": totals["num"],
            "trainable_parameters": freeze_info["trainable_parameters"],
            "total_parameters": freeze_info["total_parameters"],
            "freeze_bn": freeze_info["freeze_bn"],
        }
        curves.append(row)
        append_csv(
            Path(config["experiment_root"]) / "results" / "training_curves.csv",
            row,
            ["group", "epoch", "checkpoint_tag", "loss", "loss_cls", "loss_binary", "loss_balance", "train_acc", "samples_seen", "trainable_parameters", "total_parameters", "freeze_bn"],
        )
        ckpt_path = Path(config["experiment_root"]) / "checkpoints" / group / f"epoch{epoch:03d}.pth"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "group": group,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "config": config,
                "label_map": label_map,
                "training_curve_row": row,
            },
            ckpt_path,
        )
    return curves

