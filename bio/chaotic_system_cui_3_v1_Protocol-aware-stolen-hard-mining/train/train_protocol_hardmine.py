from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent
REPO_ROOT = BIO_ROOT.parent
DATASET_DIR = BIO_ROOT / "dataProject"
HASH_MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1"

for path in (REPO_ROOT, DATASET_DIR, HASH_MODEL_DIR):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from dataset import get_dataloaders

from bio.chaotic_system_cui_3_v1.config import dataclass_to_dict
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json, set_seed
from bio.chaotic_system_cui_3_v1.train.train_hash_stolen_key import (
    beta_for_epoch,
    bit_balance_loss,
    forward_prebinary,
    hard_negative_loss,
    load_model,
    pair_losses,
    prebinary_margin_loss,
    quantization_loss,
    teacher_pair_distance_losses,
)


DEFAULT_SOURCE_CHECKPOINT = (
    V1_ROOT
    / "checkpoints"
    / "v1_scheme3_pair_anchor_nocls"
    / "v1_scheme3_pair_anchor_nocls_best.pth"
)
DEFAULT_MINED_PAIRS = (
    EXPERIMENT_ROOT
    / "results"
    / "mining"
    / "protocol_hard_pairs_G768_p2_s8_top24.npz"
)
CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"


def build_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class MinedProtocolPairDataset(Dataset):
    def __init__(self, pairs_path: Path, max_pairs: int = 0, seed: int = 42) -> None:
        self.pairs_path = Path(pairs_path)
        if not self.pairs_path.exists():
            raise FileNotFoundError(f"mined pairs not found: {self.pairs_path}")
        with np.load(self.pairs_path, allow_pickle=False) as data:
            total = int(data["reference_distances"].shape[0])
            order = np.arange(total, dtype=np.int64)
            if int(max_pairs) > 0 and int(max_pairs) < total:
                rng = np.random.default_rng(int(seed))
                order = rng.choice(order, size=int(max_pairs), replace=False)
                order = np.sort(order)
            self.enroll_paths = data["enroll_image_paths"][order].astype(np.str_, copy=False)
            self.attack_paths = data["attack_image_paths"][order].astype(np.str_, copy=False)
            self.bit_indices = data["bit_indices"][order].astype(np.int64, copy=False)
            self.weights = data["weights"][order].astype(np.float32, copy=False)
            self.reference_distances = data["reference_distances"][order].astype(np.float32, copy=False)
            self.target_labels = data["target_labels"][order].astype(np.int64, copy=False)
            self.attack_labels = data["attack_labels"][order].astype(np.int64, copy=False)
        self.transform = build_transform()

    def __len__(self) -> int:
        return int(self.reference_distances.shape[0])

    def _load_image(self, path: str) -> torch.Tensor:
        image = Image.open(str(path)).convert("RGB")
        return self.transform(image)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "enroll_image": self._load_image(str(self.enroll_paths[index])),
            "attack_image": self._load_image(str(self.attack_paths[index])),
            "bit_indices": torch.from_numpy(self.bit_indices[index].copy()).long(),
            "weights": torch.from_numpy(self.weights[index].copy()).float(),
            "reference_distance": torch.tensor(float(self.reference_distances[index]), dtype=torch.float32),
            "target_label": torch.tensor(int(self.target_labels[index]), dtype=torch.long),
            "attack_label": torch.tensor(int(self.attack_labels[index]), dtype=torch.long),
        }


def write_history_csv(history: list[dict[str, float | int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def selected_soft_weighted_distance(
    hash_a: torch.Tensor,
    hash_b: torch.Tensor,
    bit_indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    indices = bit_indices.long()
    a = torch.gather(hash_a, dim=1, index=indices)
    b = torch.gather(hash_b, dim=1, index=indices)
    soft_mismatch = 0.5 * (1.0 - a * b)
    w = weights.float().clamp_min(1e-6)
    return torch.sum(soft_mismatch * w, dim=1) / torch.sum(w, dim=1).clamp_min(1e-6)


def protocol_hardmine_loss(
    model,
    teacher_model,
    pair_batch: dict[str, torch.Tensor],
    beta: float,
    margin: float,
    reference_uplift: float,
    teacher_enroll: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enroll = pair_batch["enroll_image"].to(device, non_blocking=True)
    attack = pair_batch["attack_image"].to(device, non_blocking=True)
    indices = pair_batch["bit_indices"].to(device, non_blocking=True)
    weights = pair_batch["weights"].to(device, non_blocking=True)
    reference = pair_batch["reference_distance"].to(device, non_blocking=True)

    batch_size = int(enroll.shape[0])
    if bool(teacher_enroll):
        if teacher_model is None:
            raise ValueError("--protocol-teacher-enroll requires a teacher model")
        with torch.no_grad():
            _, teacher_enroll_hash, _ = forward_prebinary(teacher_model, enroll, beta=beta)
            _, teacher_attack_hash, _ = forward_prebinary(teacher_model, attack, beta=beta)
        _, student_attack_hash, _ = forward_prebinary(model, attack, beta=beta)
        hash_a = teacher_enroll_hash
        hash_b = student_attack_hash
        pair_anchor = F.mse_loss(student_attack_hash, teacher_attack_hash)
    else:
        images = torch.cat([enroll, attack], dim=0)
        _, hash_code, _ = forward_prebinary(model, images, beta=beta)
        hash_a = hash_code[:batch_size]
        hash_b = hash_code[batch_size:]
        if teacher_model is None:
            pair_anchor = hash_code.new_zeros(())
        else:
            with torch.no_grad():
                _, teacher_hash_code, _ = forward_prebinary(teacher_model, images, beta=beta)
            pair_anchor = F.mse_loss(hash_code, teacher_hash_code)
    dist = selected_soft_weighted_distance(
        hash_a=hash_a,
        hash_b=hash_b,
        bit_indices=indices,
        weights=weights,
    )
    target = torch.maximum(
        torch.full_like(dist, float(margin)),
        reference + float(reference_uplift),
    )
    return F.relu(target - dist).mean(), dist.detach(), pair_anchor


def prebinary_soft_same_key_loss(z_prebinary: torch.Tensor, labels: torch.Tensor, gamma: float) -> torch.Tensor:
    if z_prebinary.shape[0] < 2:
        return z_prebinary.new_zeros(())
    soft_bits = torch.tanh(float(gamma) * z_prebinary)
    similarity = soft_bits @ soft_bits.T / float(soft_bits.shape[1])
    distances = 0.5 * (1.0 - similarity)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    pos_mask = same & ~eye
    if not torch.any(pos_mask):
        return z_prebinary.new_zeros(())
    return distances[pos_mask].mean()


def prebinary_soft_prototype_loss(z_prebinary: torch.Tensor, labels: torch.Tensor, gamma: float) -> torch.Tensor:
    if z_prebinary.shape[0] < 2:
        return z_prebinary.new_zeros(())
    soft_bits = torch.tanh(float(gamma) * z_prebinary)
    losses: list[torch.Tensor] = []
    for label in torch.unique(labels):
        mask = labels == label
        if int(torch.sum(mask).item()) < 2:
            continue
        proto_logits = z_prebinary[mask].mean(dim=0, keepdim=True)
        proto_bits = torch.tanh(float(gamma) * proto_logits)
        losses.append((0.5 * (1.0 - soft_bits[mask] * proto_bits)).mean())
    if not losses:
        return z_prebinary.new_zeros(())
    return torch.stack(losses).mean()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune with protocol-aware stolen hard-mined pairs.")
    parser.add_argument("--experiment-name", type=str, default="v1_protocol_hardmine_l015_m035")
    parser.add_argument("--source-checkpoint", type=Path, default=DEFAULT_SOURCE_CHECKPOINT)
    parser.add_argument("--mined-pairs", type=Path, default=DEFAULT_MINED_PAIRS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--protocol-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta-start", type=float, default=31.0)
    parser.add_argument("--beta-end", type=float, default=31.0)
    parser.add_argument("--lambda-cls", type=float, default=0.0)
    parser.add_argument("--lambda-same", type=float, default=0.3)
    parser.add_argument("--lambda-diff", type=float, default=0.7)
    parser.add_argument("--lambda-hard-diff", type=float, default=0.0)
    parser.add_argument("--lambda-anchor", type=float, default=1.0)
    parser.add_argument("--lambda-teacher-neg", type=float, default=0.0)
    parser.add_argument("--lambda-teacher-pos", type=float, default=0.0)
    parser.add_argument("--lambda-protocol-hard", type=float, default=0.15)
    parser.add_argument("--lambda-protocol-pair-anchor", type=float, default=0.0)
    parser.add_argument("--lambda-soft-same", type=float, default=0.0)
    parser.add_argument("--lambda-soft-proto-same", type=float, default=0.0)
    parser.add_argument("--lambda-quant", type=float, default=0.01)
    parser.add_argument("--lambda-balance", type=float, default=0.01)
    parser.add_argument("--lambda-margin", type=float, default=0.005)
    parser.add_argument("--margin-diff", type=float, default=0.50)
    parser.add_argument("--hard-margin-diff", type=float, default=0.0)
    parser.add_argument("--hard-negative-k", type=int, default=4)
    parser.add_argument("--teacher-neg-slack", type=float, default=0.0)
    parser.add_argument("--teacher-pos-slack", type=float, default=0.02)
    parser.add_argument("--teacher-neg-top-k", type=int, default=0)
    parser.add_argument("--protocol-hard-margin", type=float, default=0.35)
    parser.add_argument("--protocol-reference-uplift", type=float, default=0.0)
    parser.add_argument("--protocol-beta", type=float, default=0.0)
    parser.add_argument("--protocol-teacher-enroll", action="store_true")
    parser.add_argument("--soft-same-gamma-start", type=float, default=6.0)
    parser.add_argument("--soft-same-gamma-end", type=float, default=10.0)
    parser.add_argument("--prebinary-margin", type=float, default=0.15)
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--max-mined-pairs", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _, num_classes = get_dataloaders(batch_size=int(args.batch_size))
    pair_dataset = MinedProtocolPairDataset(args.mined_pairs, max_pairs=int(args.max_mined_pairs), seed=int(args.seed))
    pair_loader = DataLoader(
        pair_dataset,
        batch_size=int(args.protocol_batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    if len(pair_loader) <= 0:
        raise RuntimeError("protocol pair loader is empty")

    model, source_payload, hash_bit, checkpoint_num_classes = load_model(args.source_checkpoint, num_classes, device)
    teacher_model = None
    needs_teacher = (
        float(args.lambda_anchor) > 0.0
        or float(args.lambda_teacher_neg) > 0.0
        or float(args.lambda_teacher_pos) > 0.0
        or float(args.lambda_protocol_pair_anchor) > 0.0
        or bool(args.protocol_teacher_enroll)
    )
    if needs_teacher:
        teacher_model, _, _, _ = load_model(args.source_checkpoint, num_classes, device)
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)

    optimizer = optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(args.epochs), 1))

    experiment_dir = CHECKPOINT_DIR / str(args.experiment_name)
    best_path = experiment_dir / f"{args.experiment_name}_best.pth"
    last_path = experiment_dir / f"{args.experiment_name}_last.pth"
    history_json = experiment_dir / f"{args.experiment_name}_history.json"
    history_csv = experiment_dir / f"{args.experiment_name}_history.csv"

    config = vars(args).copy()
    config.update(
        {
            "source_checkpoint": str(args.source_checkpoint),
            "mined_pairs": str(args.mined_pairs),
            "hash_bit": int(hash_bit),
            "num_classes": int(checkpoint_num_classes),
            "device": str(device),
            "experiment_root": str(EXPERIMENT_ROOT),
            "num_mined_pairs_loaded": int(len(pair_dataset)),
        }
    )

    best_loss = float("inf")
    history: list[dict[str, float | int]] = []
    pair_iter = iter(pair_loader)
    for epoch in range(1, int(args.epochs) + 1):
        start = time.time()
        beta = beta_for_epoch(epoch, int(args.epochs), float(args.beta_start), float(args.beta_end))
        soft_same_gamma = beta_for_epoch(
            epoch,
            int(args.epochs),
            float(args.soft_same_gamma_start),
            float(args.soft_same_gamma_end),
        )
        model.train()
        running = {
            "loss": 0.0,
            "cls": 0.0,
            "same": 0.0,
            "diff": 0.0,
            "hard_diff": 0.0,
            "anchor": 0.0,
            "teacher_neg": 0.0,
            "teacher_pos": 0.0,
            "protocol_hard": 0.0,
            "protocol_pair_anchor": 0.0,
            "protocol_dist": 0.0,
            "soft_same": 0.0,
            "soft_proto_same": 0.0,
            "quant": 0.0,
            "balance": 0.0,
            "margin": 0.0,
            "batches": 0.0,
        }
        for batch_index, (images, labels) in enumerate(train_loader, start=1):
            if int(args.max_batches) > 0 and batch_index > int(args.max_batches):
                break
            try:
                pair_batch = next(pair_iter)
            except StopIteration:
                pair_iter = iter(pair_loader)
                pair_batch = next(pair_iter)

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            z_prebinary, hash_code, logits = forward_prebinary(model, images, beta=beta)
            loss_cls = F.cross_entropy(logits, labels)
            loss_same, loss_diff = pair_losses(hash_code, labels, margin_diff=float(args.margin_diff))
            loss_soft_same = prebinary_soft_same_key_loss(
                z_prebinary=z_prebinary,
                labels=labels,
                gamma=float(soft_same_gamma),
            )
            loss_soft_proto_same = prebinary_soft_prototype_loss(
                z_prebinary=z_prebinary,
                labels=labels,
                gamma=float(soft_same_gamma),
            )
            hard_margin = float(args.hard_margin_diff) if float(args.hard_margin_diff) > 0.0 else float(args.margin_diff)
            loss_hard_diff = hard_negative_loss(
                hash_code,
                labels,
                margin_diff=hard_margin,
                hard_negative_k=int(args.hard_negative_k),
            )
            if teacher_model is None:
                loss_anchor = hash_code.new_zeros(())
                loss_teacher_pos = hash_code.new_zeros(())
                loss_teacher_neg = hash_code.new_zeros(())
            else:
                with torch.no_grad():
                    _, teacher_hash_code, _ = forward_prebinary(teacher_model, images, beta=beta)
                loss_anchor = F.mse_loss(hash_code, teacher_hash_code)
                loss_teacher_pos, loss_teacher_neg = teacher_pair_distance_losses(
                    student_hash=hash_code,
                    teacher_hash=teacher_hash_code,
                    labels=labels,
                    neg_slack=float(args.teacher_neg_slack),
                    pos_slack=float(args.teacher_pos_slack),
                    neg_top_k=int(args.teacher_neg_top_k),
                )
            protocol_beta = float(args.protocol_beta) if float(args.protocol_beta) > 0.0 else float(beta)
            loss_protocol_hard, protocol_dist, loss_protocol_pair_anchor = protocol_hardmine_loss(
                model=model,
                teacher_model=teacher_model,
                pair_batch=pair_batch,
                beta=protocol_beta,
                margin=float(args.protocol_hard_margin),
                reference_uplift=float(args.protocol_reference_uplift),
                teacher_enroll=bool(args.protocol_teacher_enroll),
                device=device,
            )
            loss_quant = quantization_loss(hash_code)
            loss_balance = bit_balance_loss(hash_code)
            loss_margin = prebinary_margin_loss(z_prebinary, margin=float(args.prebinary_margin))

            loss = (
                float(args.lambda_cls) * loss_cls
                + float(args.lambda_same) * loss_same
                + float(args.lambda_diff) * loss_diff
                + float(args.lambda_hard_diff) * loss_hard_diff
                + float(args.lambda_anchor) * loss_anchor
                + float(args.lambda_teacher_neg) * loss_teacher_neg
                + float(args.lambda_teacher_pos) * loss_teacher_pos
                + float(args.lambda_protocol_hard) * loss_protocol_hard
                + float(args.lambda_protocol_pair_anchor) * loss_protocol_pair_anchor
                + float(args.lambda_soft_same) * loss_soft_same
                + float(args.lambda_soft_proto_same) * loss_soft_proto_same
                + float(args.lambda_quant) * loss_quant
                + float(args.lambda_balance) * loss_balance
                + float(args.lambda_margin) * loss_margin
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
            optimizer.step()

            running["loss"] += float(loss.item())
            running["cls"] += float(loss_cls.item())
            running["same"] += float(loss_same.item())
            running["diff"] += float(loss_diff.item())
            running["hard_diff"] += float(loss_hard_diff.item())
            running["anchor"] += float(loss_anchor.item())
            running["teacher_neg"] += float(loss_teacher_neg.item())
            running["teacher_pos"] += float(loss_teacher_pos.item())
            running["protocol_hard"] += float(loss_protocol_hard.item())
            running["protocol_pair_anchor"] += float(loss_protocol_pair_anchor.item())
            running["protocol_dist"] += float(torch.mean(protocol_dist).item())
            running["soft_same"] += float(loss_soft_same.item())
            running["soft_proto_same"] += float(loss_soft_proto_same.item())
            running["quant"] += float(loss_quant.item())
            running["balance"] += float(loss_balance.item())
            running["margin"] += float(loss_margin.item())
            running["batches"] += 1.0

        scheduler.step()
        denom = max(running["batches"], 1.0)
        row = {
            "epoch": int(epoch),
            "beta": float(beta),
            "protocol_beta": float(args.protocol_beta) if float(args.protocol_beta) > 0.0 else float(beta),
            "soft_same_gamma": float(soft_same_gamma),
            "loss": float(running["loss"] / denom),
            "cls": float(running["cls"] / denom),
            "same": float(running["same"] / denom),
            "diff": float(running["diff"] / denom),
            "hard_diff": float(running["hard_diff"] / denom),
            "anchor": float(running["anchor"] / denom),
            "teacher_neg": float(running["teacher_neg"] / denom),
            "teacher_pos": float(running["teacher_pos"] / denom),
            "protocol_hard": float(running["protocol_hard"] / denom),
            "protocol_pair_anchor": float(running["protocol_pair_anchor"] / denom),
            "protocol_dist": float(running["protocol_dist"] / denom),
            "soft_same": float(running["soft_same"] / denom),
            "soft_proto_same": float(running["soft_proto_same"] / denom),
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
            f"loss={row['loss']:.4f} same={row['same']:.4f} diff={row['diff']:.4f} "
            f"anchor={row['anchor']:.4f} proto={row['protocol_hard']:.4f} "
            f"proto_anchor={row['protocol_pair_anchor']:.4f} proto_dist={row['protocol_dist']:.4f} "
            f"soft_same={row['soft_same']:.4f} soft_proto={row['soft_proto_same']:.4f} "
            f"gamma={row['soft_same_gamma']:.2f}"
        )

    print(f"best checkpoint: {best_path}")
    print(f"last checkpoint: {last_path}")
    print(f"history json   : {history_json}")


if __name__ == "__main__":
    main()
