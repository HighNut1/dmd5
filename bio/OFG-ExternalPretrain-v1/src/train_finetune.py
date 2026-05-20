from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .datahub_loader import make_loader
from .model_loader import freeze_for_stage, loader_mode_for_group, optimizer_for_stage, set_bn_eval
from .train_external import hash_losses, unpack_batch


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def train_finetune(
    group: str,
    model: nn.Module,
    config: dict[str, Any],
    fvc2004_label_map: dict[str, int],
    device: torch.device,
) -> list[dict[str, Any]]:
    mode = loader_mode_for_group(group)
    loader = make_loader(
        config["fvc2004_train_manifest"],
        fvc2004_label_map,
        int(config["batch_size"]),
        int(config.get("num_workers", 0)),
        mode,
        shuffle=True,
        require_label=True,
    )
    freeze_info = freeze_for_stage(model, group, "fvc2004_finetune", config)
    optimizer = optimizer_for_stage(model, group, "finetune", config)
    criterion = nn.CrossEntropyLoss()
    curves: list[dict[str, Any]] = []
    max_train_batches = int(config.get("max_finetune_train_batches", 0) or 0)
    for epoch in range(1, int(config["finetune_epochs"]) + 1):
        model.train()
        if bool(config.get("freeze_bn", True)):
            set_bn_eval(model)
        totals = {"loss": 0.0, "cls": 0.0, "binary": 0.0, "balance": 0.0, "acc": 0.0, "num": 0.0}
        for batch_idx, batch in enumerate(loader, start=1):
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
        tag = f"finetune_epoch{epoch:03d}"
        ckpt_path = Path(config["experiment_root"]) / "checkpoints" / "fvc2004_finetune" / group / f"{tag}.pth"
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
            **freeze_info,
        }
        torch.save(
            {
                "group": group,
                "stage": "fvc2004_finetune",
                "epoch": epoch,
                "checkpoint_tag": tag,
                "model_state_dict": model.state_dict(),
                "config": config,
                "fvc2004_label_map": fvc2004_label_map,
                "training_curve_row": row,
            },
            ckpt_path,
        )
        curves.append(row)
        append_csv(
            Path(config["experiment_root"]) / "results" / "training_curves_finetune.csv",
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
                "trainable_parameters",
                "total_parameters",
                "freeze_bn",
                "freeze_layer1_to_layer3",
            ],
        )
    return curves
