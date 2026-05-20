from __future__ import annotations

import argparse
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from shared import get_dataloaders, get_device, save_json


class HashClassificationLoss(nn.Module):
    def __init__(self, alpha_quant: float = 0.01, alpha_balance: float = 0.01):
        super().__init__()
        self.criterion_cls = nn.CrossEntropyLoss()
        self.alpha_quant = float(alpha_quant)
        self.alpha_balance = float(alpha_balance)

    def forward(
        self,
        hash_code: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss_id = self.criterion_cls(logits, labels)
        loss_quant = torch.mean((torch.abs(hash_code) - 1.0).pow(2))
        bit_mean = torch.mean(hash_code, dim=0)
        loss_balance = torch.mean(bit_mean.pow(2))
        total = loss_id + self.alpha_quant * loss_quant + self.alpha_balance * loss_balance

        return total, {
            "loss_base": total.detach(),
            "loss_id": loss_id.detach(),
            "loss_quant": loss_quant.detach(),
            "loss_balance": loss_balance.detach(),
            "hash_abs_mean": torch.mean(torch.abs(hash_code)).detach(),
            "near_zero_ratio": torch.mean((torch.abs(hash_code) < 0.15).float()).detach(),
        }


def build_train_argparser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hash-bit", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_linear_beta(epoch: int, total_epochs: int, beta_start: float, beta_end: float) -> float:
    if total_epochs <= 1:
        return float(beta_end)
    ratio = (epoch - 1) / (total_epochs - 1)
    return float(beta_start + (beta_end - beta_start) * ratio)


def _as_float_stats(stats: dict[str, torch.Tensor]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in stats.items():
        if isinstance(value, torch.Tensor):
            result[key] = float(value.detach().cpu().item())
        else:
            result[key] = float(value)
    return result


def train_experiment(
    *,
    config: Any,
    args: argparse.Namespace,
    build_model: Callable[[int, int, bool], nn.Module],
    experiment_dir: Path,
) -> dict[str, Any]:
    seed = int(args.seed if args.seed is not None else config.SEED)
    epochs = int(args.epochs if args.epochs is not None else config.EPOCHS)
    batch_size = int(args.batch_size if args.batch_size is not None else config.BATCH_SIZE)
    hash_bit = int(args.hash_bit if args.hash_bit is not None else config.HASH_BIT)
    learning_rate = float(
        args.learning_rate if args.learning_rate is not None else config.LEARNING_RATE
    )
    weight_decay = float(
        args.weight_decay if args.weight_decay is not None else config.WEIGHT_DECAY
    )
    pretrained = bool(config.PRETRAINED) and not bool(args.no_pretrained)
    max_batches = args.max_batches

    checkpoint_dir = experiment_dir / "checkpoints"
    result_dir = experiment_dir / "results"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = get_device()

    print(f"[train] device={device}")
    print(f"[train] experiment={config.EXPERIMENT_NAME}")
    print(f"[train] batch_size={batch_size}, epochs={epochs}, hash_bit={hash_bit}")
    print(f"[train] lr={learning_rate}, weight_decay={weight_decay}, pretrained={pretrained}")

    train_loader, _, num_classes = get_dataloaders(batch_size=batch_size)
    print(f"[train] num_classes={num_classes}, train_batches={len(train_loader)}")

    model = build_model(num_classes=num_classes, hash_bit=hash_bit, pretrained=pretrained).to(device)
    criterion = HashClassificationLoss(
        alpha_quant=config.ALPHA_QUANT,
        alpha_balance=config.ALPHA_BALANCE,
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_loss = float("inf")
    best_path = checkpoint_dir / f"{config.EXPERIMENT_NAME}_best.pth"
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        beta = get_linear_beta(epoch, epochs, config.BETA_START, config.BETA_END)
        running: defaultdict[str, float] = defaultdict(float)
        steps = 0

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images, beta=beta)
            base_loss, base_stats = criterion(
                outputs["hash_code"],
                outputs["logits"],
                labels,
            )
            aux_loss, aux_stats = model.compute_aux_loss(outputs)
            total_loss = base_loss + aux_loss
            total_loss.backward()
            optimizer.step()

            merged_stats = {
                "loss_total": total_loss.detach(),
                **base_stats,
                **aux_stats,
            }
            for key, value in _as_float_stats(merged_stats).items():
                running[key] += value

            steps += 1
            if max_batches is not None and batch_idx >= max_batches:
                break

        averaged = {key: value / max(steps, 1) for key, value in running.items()}
        averaged["epoch"] = epoch
        averaged["beta"] = beta
        averaged["duration_sec"] = time.time() - epoch_start
        history.append(averaged)

        print(
            f"[epoch {epoch:02d}/{epochs}] beta={beta:.2f} "
            f"loss={averaged['loss_total']:.4f} "
            f"id={averaged['loss_id']:.4f} "
            f"quant={averaged['loss_quant']:.4f} "
            f"balance={averaged['loss_balance']:.4f}"
        )
        if "loss_diversity" in averaged:
            print(f"  diversity={averaged['loss_diversity']:.4f}")
        if "loss_gate_balance" in averaged:
            print(f"  gate_balance={averaged['loss_gate_balance']:.4f}")

        if averaged["loss_total"] < best_loss:
            best_loss = averaged["loss_total"]
            torch.save(
                {
                    "epoch": epoch,
                    "beta": beta,
                    "best_loss": best_loss,
                    "num_classes": num_classes,
                    "hash_bit": hash_bit,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                best_path,
            )
            print(f"[train] saved best checkpoint to {best_path}")

    summary = {
        "experiment": config.EXPERIMENT_NAME,
        "best_loss": best_loss,
        "checkpoint_path": str(best_path),
        "epochs": epochs,
        "batch_size": batch_size,
        "hash_bit": hash_bit,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "pretrained": pretrained,
        "history": history,
    }
    save_json(summary, result_dir / "train_summary.json")
    return summary
