from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent
DATASET_DIR = BIO_ROOT / "dataProject"
HASH_MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"

for path in (REPO_ROOT, DATASET_DIR, HASH_MODEL_DIR):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from dataset import get_dataloaders
from model import FingerprintHashNet

from bio.chaotic_system_cui_3_v1.config import CHECKPOINT_DIR, dataclass_to_dict
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json, set_seed


DEFAULT_SOURCE_CHECKPOINT = BIO_ROOT / "checkpoints" / "best_hashing_model.pth"


def infer_hash_bit(checkpoint: dict[str, Any], fallback: int = 1024) -> int:
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    weight = state_dict.get("hash_layer.fc.weight")
    if weight is not None:
        return int(weight.shape[0])
    cfg = checkpoint.get("config", {})
    return int(cfg.get("hash_bit", fallback))


def infer_num_classes(checkpoint: dict[str, Any], fallback: int) -> int:
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    weight = state_dict.get("classifier.weight")
    if weight is not None:
        return int(weight.shape[0])
    cfg = checkpoint.get("config", {})
    return int(cfg.get("num_classes", fallback))


def load_model(source_checkpoint: Path, num_classes: int, device: torch.device):
    checkpoint = torch.load(Path(source_checkpoint), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    hash_bit = infer_hash_bit(checkpoint)
    checkpoint_num_classes = infer_num_classes(checkpoint, fallback=num_classes)
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is not None and int(classifier_weight.shape[0]) != int(num_classes):
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("classifier.")
        }
        print(
            "reset classifier head: "
            f"checkpoint classes={checkpoint_num_classes}, current classes={num_classes}"
        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"checkpoint loaded with missing={missing}, unexpected={unexpected}")
    return model.to(device), checkpoint, hash_bit, num_classes


def forward_prebinary(model: FingerprintHashNet, images: torch.Tensor, beta: float):
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    z_prebinary = model.hash_layer.fc(features)
    hash_code = torch.tanh(float(beta) * z_prebinary)
    logits = model.classifier(hash_code)
    return z_prebinary, hash_code, logits


def soft_hamming_distance(hash_code: torch.Tensor) -> torch.Tensor:
    similarity = hash_code @ hash_code.T / float(hash_code.shape[1])
    return 0.5 * (1.0 - similarity)


def pair_losses(hash_code: torch.Tensor, labels: torch.Tensor, margin_diff: float) -> tuple[torch.Tensor, torch.Tensor]:
    distances = soft_hamming_distance(hash_code)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    pos_mask = same & ~eye
    neg_mask = ~same
    same_loss = distances[pos_mask].mean() if torch.any(pos_mask) else hash_code.new_zeros(())
    diff_loss = F.relu(float(margin_diff) - distances[neg_mask]).mean() if torch.any(neg_mask) else hash_code.new_zeros(())
    return same_loss, diff_loss


def prebinary_margin_loss(z_prebinary: torch.Tensor, margin: float) -> torch.Tensor:
    penalty = F.relu(float(margin) - torch.abs(z_prebinary))
    return torch.mean(penalty**2)


def bit_balance_loss(hash_code: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.mean(hash_code, dim=0) ** 2)


def quantization_loss(hash_code: torch.Tensor) -> torch.Tensor:
    return torch.mean((torch.abs(hash_code) - 1.0) ** 2)


def beta_for_epoch(epoch: int, epochs: int, beta_start: float, beta_end: float) -> float:
    if epochs <= 1:
        return float(beta_end)
    ratio = float(epoch - 1) / float(epochs - 1)
    return float(beta_start + (beta_end - beta_start) * ratio)


def write_history_csv(history: list[dict[str, float | int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune the raw hash backbone for same-key/stolen-key separation.")
    parser.add_argument("--experiment-name", type=str, default="hash_stolen_key_v1")
    parser.add_argument("--source-checkpoint", type=Path, default=DEFAULT_SOURCE_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta-start", type=float, default=8.0)
    parser.add_argument("--beta-end", type=float, default=24.0)
    parser.add_argument("--lambda-cls", type=float, default=1.0)
    parser.add_argument("--lambda-same", type=float, default=0.5)
    parser.add_argument("--lambda-diff", type=float, default=0.5)
    parser.add_argument("--lambda-anchor", type=float, default=0.1)
    parser.add_argument("--lambda-quant", type=float, default=0.01)
    parser.add_argument("--lambda-balance", type=float, default=0.02)
    parser.add_argument("--lambda-margin", type=float, default=0.01)
    parser.add_argument("--margin-diff", type=float, default=0.45)
    parser.add_argument("--prebinary-margin", type=float, default=0.15)
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _, num_classes = get_dataloaders(batch_size=args.batch_size)
    if int(args.num_workers) != 4:
        train_loader.num_workers = int(args.num_workers)

    model, source_payload, hash_bit, checkpoint_num_classes = load_model(args.source_checkpoint, num_classes, device)
    teacher_model = None
    if float(args.lambda_anchor) > 0.0:
        teacher_model, _, _, _ = load_model(args.source_checkpoint, num_classes, device)
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(args.epochs), 1))

    experiment_dir = CHECKPOINT_DIR / args.experiment_name
    best_path = experiment_dir / f"{args.experiment_name}_best.pth"
    last_path = experiment_dir / f"{args.experiment_name}_last.pth"
    history_json = experiment_dir / f"{args.experiment_name}_history.json"
    history_csv = experiment_dir / f"{args.experiment_name}_history.csv"

    config = vars(args).copy()
    config.update(
        {
            "source_checkpoint": str(args.source_checkpoint),
            "hash_bit": int(hash_bit),
            "num_classes": int(checkpoint_num_classes),
            "device": str(device),
        }
    )

    best_loss = float("inf")
    history: list[dict[str, float | int]] = []
    for epoch in range(1, int(args.epochs) + 1):
        start = time.time()
        beta = beta_for_epoch(epoch, int(args.epochs), args.beta_start, args.beta_end)
        model.train()
        running = {
            "loss": 0.0,
            "cls": 0.0,
            "same": 0.0,
            "diff": 0.0,
            "anchor": 0.0,
            "quant": 0.0,
            "balance": 0.0,
            "margin": 0.0,
            "batches": 0.0,
        }
        for batch_index, (images, labels) in enumerate(train_loader, start=1):
            if args.max_batches > 0 and batch_index > int(args.max_batches):
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            z_prebinary, hash_code, logits = forward_prebinary(model, images, beta=beta)
            loss_cls = F.cross_entropy(logits, labels)
            loss_same, loss_diff = pair_losses(hash_code, labels, margin_diff=args.margin_diff)
            if teacher_model is None:
                loss_anchor = hash_code.new_zeros(())
            else:
                with torch.no_grad():
                    _, teacher_hash_code, _ = forward_prebinary(teacher_model, images, beta=beta)
                loss_anchor = F.mse_loss(hash_code, teacher_hash_code)
            loss_quant = quantization_loss(hash_code)
            loss_balance = bit_balance_loss(hash_code)
            loss_margin = prebinary_margin_loss(z_prebinary, margin=args.prebinary_margin)
            loss = (
                args.lambda_cls * loss_cls
                + args.lambda_same * loss_same
                + args.lambda_diff * loss_diff
                + args.lambda_anchor * loss_anchor
                + args.lambda_quant * loss_quant
                + args.lambda_balance * loss_balance
                + args.lambda_margin * loss_margin
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()

            running["loss"] += float(loss.item())
            running["cls"] += float(loss_cls.item())
            running["same"] += float(loss_same.item())
            running["diff"] += float(loss_diff.item())
            running["anchor"] += float(loss_anchor.item())
            running["quant"] += float(loss_quant.item())
            running["balance"] += float(loss_balance.item())
            running["margin"] += float(loss_margin.item())
            running["batches"] += 1.0

        scheduler.step()
        denom = max(running["batches"], 1.0)
        row = {
            "epoch": int(epoch),
            "beta": float(beta),
            "loss": float(running["loss"] / denom),
            "cls": float(running["cls"] / denom),
            "same": float(running["same"] / denom),
            "diff": float(running["diff"] / denom),
            "anchor": float(running["anchor"] / denom),
            "quant": float(running["quant"] / denom),
            "balance": float(running["balance"] / denom),
            "margin": float(running["margin"] / denom),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(time.time() - start),
        }
        history.append(row)

        payload = {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_loss": float(min(best_loss, row["loss"])),
            "config": dataclass_to_dict(config),
            "source_checkpoint_payload_keys": sorted(source_payload.keys()) if isinstance(source_payload, dict) else [],
            "history": history,
        }
        last_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, last_path)
        if row["loss"] < best_loss:
            best_loss = float(row["loss"])
            torch.save(payload, best_path)

        save_json({"config": config, "best_loss": best_loss, "history": history}, history_json)
        write_history_csv(history, history_csv)
        print(
            f"epoch {epoch:03d}/{int(args.epochs):03d} beta={beta:.2f} "
            f"loss={row['loss']:.4f} cls={row['cls']:.4f} same={row['same']:.4f} "
            f"diff={row['diff']:.4f} anchor={row['anchor']:.4f}"
        )

    print(f"best checkpoint: {best_path}")
    print(f"last checkpoint: {last_path}")
    print(f"history json   : {history_json}")


if __name__ == "__main__":
    main()
