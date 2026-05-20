from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, pstdev
from types import SimpleNamespace
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms


WHY_ROOT = Path(__file__).resolve().parent
BIO_ROOT = WHY_ROOT.parent
REPO_ROOT = BIO_ROOT.parent
DATASET_DIR = BIO_ROOT / "dataProject"
HASH_MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"
KCNCT_COMPARE_DIR = BIO_ROOT / "KC-NCT-v5.3-improve" / "KC-NCT+CTMvsRaw+CTM"

for import_path in (str(KCNCT_COMPARE_DIR), str(REPO_ROOT), str(DATASET_DIR), str(HASH_MODEL_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from dataset import FingerprintDataset, TEST_DIR, TRAIN_DIR, build_global_id_to_label
from model import FingerprintHashNet
from eval import ctm_hybrid


CONFIG_DIR = WHY_ROOT / "configs"
CHECKPOINT_DIR = WHY_ROOT / "checkpoints"
EMBEDDING_DIR = WHY_ROOT / "embeddings"
REPORT_DIR = WHY_ROOT / "reports"
RESULT_DIR = WHY_ROOT / "results"
SUMMARY_CSV = RESULT_DIR / "why_improve_attribution_summary.csv"
SUMMARY_JSON = RESULT_DIR / "why_improve_attribution_summary.json"
README_PATH = WHY_ROOT / "README_why_improve.md"

START_CHECKPOINT = BIO_ROOT / "checkpoints" / "best_hashing_model.pth"
CURRENT_REFERENCE_EMBEDDING = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)
HISTORICAL_E3_HISTORY = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "checkpoints"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7_history.json"
)
RAW_ALIGNMENT_JSON = (
    BIO_ROOT
    / "KC-NCT-v5.3-improve"
    / "RawCTM_protocol_alignment"
    / "results"
    / "raw_ctm_protocol_alignment_summary.json"
)

CHAOS_MASTER_KEY = "chaotic_system_cui_3_v1_kc_nct_v1"
CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
CONFIDENCE_POWER = 2.0
NUM_CTM_SEEDS = 10
SEED_PREFIX = "stability"
CTM_SELECTOR_MODE = "random"
EPS = 1e-6

KNOWN_BASELINES = {
    "R0_old_best_raw": {
        "checkpoint": str(START_CHECKPOINT),
        "full1024_eer": 0.085057,
        "old_EA_CTM_G768_stolen_key_eer": 0.084893,
        "new_CTM_weighted_G768_stolen_key_eer": 0.082545,
    },
    "R1_current_raw_embedding_reference": {
        "embedding": str(CURRENT_REFERENCE_EMBEDDING),
        "full1024_eer": 0.076355,
        "new_CTM_unweighted_G768_stolen_key_eer": 0.080000,
        "new_CTM_weighted_G768_stolen_key_eer": 0.078670,
        "unknown_key_eer": 0.000131,
    },
    "KC_NCT_v5_3_quant_conf": {
        "mean_stolen_key_eer": 0.152540,
    },
}


@dataclass
class GroupConfig:
    group_name: str
    group_type: str
    seed: int = 44
    start_checkpoint: str = str(START_CHECKPOINT)
    use_softsame: bool = True
    lambda_softsame: float = 0.60
    use_proto: bool = True
    lambda_proto: float = 0.30
    use_anchor: bool = True
    lambda_anchor: float = 0.08
    gamma_start: float = 22.0
    gamma_end: float = 28.0
    gamma_schedule: str = "linear"
    lr: float = 1e-7
    epochs: int = 3
    max_train_samples: int = 0
    max_batches: int = 0
    batch_size: int = 64
    num_workers: int = 4
    weight_decay: float = 1e-5
    beta_start: float = 31.0
    beta_end: float = 31.0
    lambda_cls: float = 0.0
    lambda_same: float = 0.02
    lambda_diff: float = 1.10
    lambda_quant: float = 0.005
    lambda_balance: float = 0.005
    lambda_margin: float = 0.005
    margin_diff: float = 0.50
    prebinary_margin: float = 0.15
    grad_clip_norm: float = 5.0
    reproduction_type: str = "restricted_approximation"
    notes: str = ""
    no_hard_mining: bool = True
    no_kcnct_training: bool = True

    def checkpoint_path(self) -> Path:
        return CHECKPOINT_DIR / self.group_name / f"{self.group_name}_best.pth"

    def last_checkpoint_path(self) -> Path:
        return CHECKPOINT_DIR / self.group_name / f"{self.group_name}_last.pth"

    def history_json_path(self) -> Path:
        return REPORT_DIR / f"{self.group_name}_history.json"

    def history_csv_path(self) -> Path:
        return REPORT_DIR / f"{self.group_name}_history.csv"

    def config_path(self) -> Path:
        return CONFIG_DIR / f"{self.group_name}.yaml"

    def embedding_path(self) -> Path:
        return EMBEDDING_DIR / f"{self.group_name}_test_embeddings.npz"


@dataclass
class EmbeddingSource:
    group_name: str
    embedding_path: Path
    records: list[Any]
    grouped: dict[str, list[Any]]
    binary_map: dict[str, np.ndarray]
    confidence_map: dict[str, np.ndarray]
    raw_confidence_map: dict[str, np.ndarray]


def assert_inside_why(path: Path) -> None:
    path = Path(path).resolve()
    root = WHY_ROOT.resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"refusing to write outside WhyImprove: {path}")


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CHECKPOINT_DIR, EMBEDDING_DIR, REPORT_DIR, RESULT_DIR):
        assert_inside_why(path)
        path.mkdir(parents=True, exist_ok=True)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float):
        return obj
    return obj


def save_json(obj: Any, path: Path) -> None:
    assert_inside_why(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(obj), handle, indent=2, ensure_ascii=False)


def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str] | None = None) -> None:
    assert_inside_why(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_simple_yaml(data: dict[str, Any], path: Path) -> None:
    assert_inside_why(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Auto-generated by run_why_improve_attribution.py"]
    for key, value in data.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        elif value is None:
            rendered = "null"
        elif isinstance(value, (int, float)):
            rendered = repr(value)
        else:
            rendered = json.dumps(value, ensure_ascii=False)
        lines.append(f"{key}: {rendered}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class MetadataFingerprintDataset(Dataset):
    def __init__(self, data_dir: str | Path, transform, id_to_label: dict[str, int]) -> None:
        self.base = FingerprintDataset(
            data_dir=str(data_dir),
            transform=transform,
            id_to_label=id_to_label,
            return_finger_id=True,
        )
        self.base.image_paths = sorted(self.base.image_paths)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image, label, user_id = self.base[index]
        image_path = self.base.image_paths[index]
        stem = Path(image_path).stem
        parts = stem.split("_")
        impression = 0
        if len(parts) > 1:
            digits = "".join(ch for ch in parts[1] if ch.isdigit())
            impression = int(digits) if digits else 0
        variant = "_".join(parts[2:]) if len(parts) > 2 else ""
        return {
            "image": image,
            "label": int(label),
            "user_id": str(user_id),
            "impression_id": int(impression),
            "variant": str(variant),
            "image_path": str(image_path),
        }


def build_train_loader(cfg: GroupConfig) -> tuple[DataLoader, int]:
    id_to_label = build_global_id_to_label(TRAIN_DIR, TEST_DIR)
    dataset = FingerprintDataset(
        data_dir=str(TRAIN_DIR),
        transform=build_transform(),
        id_to_label=id_to_label,
        return_finger_id=False,
    )
    if int(cfg.max_train_samples) > 0 and int(cfg.max_train_samples) < len(dataset):
        rng = np.random.default_rng(int(cfg.seed))
        indices = np.sort(rng.choice(np.arange(len(dataset)), size=int(cfg.max_train_samples), replace=False))
        dataset = Subset(dataset, indices.tolist())
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        num_workers=int(cfg.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    return loader, len(id_to_label)


def build_test_loader(batch_size: int, num_workers: int) -> tuple[DataLoader, int]:
    id_to_label = build_global_id_to_label(TRAIN_DIR, TEST_DIR)
    dataset = MetadataFingerprintDataset(TEST_DIR, transform=build_transform(), id_to_label=id_to_label)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    return loader, len(id_to_label)


def infer_hash_bit(checkpoint: dict[str, Any], fallback: int = 1024) -> int:
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    weight = state_dict.get("hash_layer.fc.weight")
    if weight is not None:
        return int(weight.shape[0])
    cfg = checkpoint.get("config", {})
    return int(cfg.get("hash_bit", fallback)) if isinstance(cfg, dict) else fallback


def infer_num_classes(checkpoint: dict[str, Any], fallback: int) -> int:
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    weight = state_dict.get("classifier.weight")
    if weight is not None:
        return int(weight.shape[0])
    cfg = checkpoint.get("config", {})
    return int(cfg.get("num_classes", fallback)) if isinstance(cfg, dict) else fallback


def load_model_for_training(checkpoint_path: Path, num_classes: int, device: torch.device):
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    hash_bit = infer_hash_bit(checkpoint)
    checkpoint_classes = infer_num_classes(checkpoint, fallback=num_classes)
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    if "classifier.weight" in state_dict and int(state_dict["classifier.weight"].shape[0]) != int(num_classes):
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("classifier.")}
        print(f"reset classifier head: checkpoint classes={checkpoint_classes}, current classes={num_classes}", flush=True)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"checkpoint loaded with missing={missing}, unexpected={unexpected}", flush=True)
    return model.to(device), checkpoint, hash_bit, checkpoint_classes


def load_model_for_export(checkpoint_path: Path, num_classes: int, device: torch.device):
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    hash_bit = infer_hash_bit(checkpoint)
    checkpoint_classes = infer_num_classes(checkpoint, fallback=num_classes)
    model = FingerprintHashNet(num_classes=checkpoint_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"checkpoint loaded with missing={missing}, unexpected={unexpected}", flush=True)
    model.to(device)
    model.eval()
    return model, checkpoint, hash_bit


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


def beta_for_epoch(epoch: int, epochs: int, start: float, end: float) -> float:
    if int(epochs) <= 1:
        return float(end)
    ratio = float(epoch - 1) / float(epochs - 1)
    return float(start + (end - start) * ratio)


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


def train_group(cfg: GroupConfig, device: torch.device, force: bool = False) -> list[dict[str, float | int]]:
    if cfg.group_name == "R0_old_best_raw":
        return []
    if cfg.checkpoint_path().exists() and cfg.history_json_path().exists() and not force:
        with open(cfg.history_json_path(), "r", encoding="utf-8") as handle:
            return list(json.load(handle).get("history", []))

    set_seed(int(cfg.seed))
    loader, num_classes = build_train_loader(cfg)
    if len(loader) <= 0:
        raise RuntimeError("train loader is empty")
    model, source_payload, hash_bit, checkpoint_classes = load_model_for_training(
        Path(cfg.start_checkpoint),
        num_classes=num_classes,
        device=device,
    )
    teacher_model = None
    if bool(cfg.use_anchor) and float(cfg.lambda_anchor) > 0.0:
        teacher_model, _, _, _ = load_model_for_training(Path(cfg.start_checkpoint), num_classes=num_classes, device=device)
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)

    optimizer = optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(cfg.epochs), 1))
    best_loss = float("inf")
    history: list[dict[str, float | int]] = []

    for epoch in range(1, int(cfg.epochs) + 1):
        start_time = time.time()
        beta = beta_for_epoch(epoch, int(cfg.epochs), float(cfg.beta_start), float(cfg.beta_end))
        gamma = beta_for_epoch(epoch, int(cfg.epochs), float(cfg.gamma_start), float(cfg.gamma_end))
        model.train()
        running = {
            "loss": 0.0,
            "cls": 0.0,
            "same": 0.0,
            "diff": 0.0,
            "anchor": 0.0,
            "soft_same": 0.0,
            "soft_proto_same": 0.0,
            "quant": 0.0,
            "balance": 0.0,
            "margin": 0.0,
            "batches": 0.0,
        }
        for batch_index, (images, labels) in enumerate(loader, start=1):
            if int(cfg.max_batches) > 0 and batch_index > int(cfg.max_batches):
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            z_prebinary, hash_code, logits = forward_prebinary(model, images, beta=beta)
            loss_cls = F.cross_entropy(logits, labels)
            loss_same, loss_diff = pair_losses(hash_code, labels, margin_diff=float(cfg.margin_diff))
            loss_soft_same = prebinary_soft_same_key_loss(z_prebinary, labels, gamma=gamma)
            loss_soft_proto = prebinary_soft_prototype_loss(z_prebinary, labels, gamma=gamma)
            if teacher_model is None:
                loss_anchor = hash_code.new_zeros(())
            else:
                with torch.no_grad():
                    _, teacher_hash, _ = forward_prebinary(teacher_model, images, beta=beta)
                loss_anchor = F.mse_loss(hash_code, teacher_hash)
            loss_quant = quantization_loss(hash_code)
            loss_balance = bit_balance_loss(hash_code)
            loss_margin = prebinary_margin_loss(z_prebinary, margin=float(cfg.prebinary_margin))
            loss = (
                float(cfg.lambda_cls) * loss_cls
                + float(cfg.lambda_same) * loss_same
                + float(cfg.lambda_diff) * loss_diff
                + (float(cfg.lambda_softsame) if cfg.use_softsame else 0.0) * loss_soft_same
                + (float(cfg.lambda_proto) if cfg.use_proto else 0.0) * loss_soft_proto
                + (float(cfg.lambda_anchor) if cfg.use_anchor else 0.0) * loss_anchor
                + float(cfg.lambda_quant) * loss_quant
                + float(cfg.lambda_balance) * loss_balance
                + float(cfg.lambda_margin) * loss_margin
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip_norm))
            optimizer.step()

            running["loss"] += float(loss.item())
            running["cls"] += float(loss_cls.item())
            running["same"] += float(loss_same.item())
            running["diff"] += float(loss_diff.item())
            running["anchor"] += float(loss_anchor.item())
            running["soft_same"] += float(loss_soft_same.item())
            running["soft_proto_same"] += float(loss_soft_proto.item())
            running["quant"] += float(loss_quant.item())
            running["balance"] += float(loss_balance.item())
            running["margin"] += float(loss_margin.item())
            running["batches"] += 1.0

        scheduler.step()
        denom = max(float(running["batches"]), 1.0)
        row = {
            "epoch": int(epoch),
            "beta": float(beta),
            "soft_same_gamma": float(gamma),
            "loss": float(running["loss"] / denom),
            "cls": float(running["cls"] / denom),
            "same": float(running["same"] / denom),
            "diff": float(running["diff"] / denom),
            "anchor": float(running["anchor"] / denom),
            "soft_same": float(running["soft_same"] / denom),
            "soft_proto_same": float(running["soft_proto_same"] / denom),
            "quant": float(running["quant"] / denom),
            "balance": float(running["balance"] / denom),
            "margin": float(running["margin"] / denom),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(time.time() - start_time),
            "batches": int(running["batches"]),
        }
        history.append(row)

        payload = {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_loss": float(min(best_loss, row["loss"])),
            "config": json_safe(asdict(cfg)),
            "hash_bit": int(hash_bit),
            "num_classes": int(num_classes),
            "checkpoint_num_classes": int(checkpoint_classes),
            "source_checkpoint_payload_keys": sorted(source_payload.keys()) if isinstance(source_payload, dict) else [],
            "history": history,
            "whyimprove_restrictions": {
                "no_hard_mining": True,
                "no_kcnct_training": True,
                "writes_only_under": str(WHY_ROOT),
            },
        }
        assert_inside_why(cfg.last_checkpoint_path())
        cfg.last_checkpoint_path().parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cfg.last_checkpoint_path())
        if row["loss"] < best_loss:
            best_loss = float(row["loss"])
            assert_inside_why(cfg.checkpoint_path())
            torch.save(payload, cfg.checkpoint_path())

        save_json({"config": asdict(cfg), "best_loss": best_loss, "history": history}, cfg.history_json_path())
        write_csv(history, cfg.history_csv_path())
        print(
            f"{cfg.group_name} epoch {epoch:03d}/{int(cfg.epochs):03d} "
            f"loss={row['loss']:.6f} same={row['same']:.6f} diff={row['diff']:.6f} "
            f"soft={row['soft_same']:.6f} proto={row['soft_proto_same']:.6f} "
            f"anchor={row['anchor']:.6f} gamma={gamma:.2f}",
            flush=True,
        )
    return history


def export_test_embeddings(checkpoint_path: Path, output_path: Path, batch_size: int, num_workers: int, eval_beta: float = 31.0) -> dict[str, Any]:
    if output_path.exists():
        with np.load(output_path, allow_pickle=False) as data:
            return {
                "path": str(output_path),
                "num_records": int(data["embeddings"].shape[0]),
                "embedding_shape": list(data["embeddings"].shape),
                "sha256": sha256(output_path),
                "status": "exists",
            }
    assert_inside_why(output_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, num_classes = build_test_loader(batch_size=batch_size, num_workers=num_workers)
    model, _checkpoint, hash_bit = load_model_for_export(Path(checkpoint_path), num_classes=num_classes, device=device)
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            features = model.backbone(images)
            features = features.view(features.size(0), -1)
            embeddings = model.hash_layer.fc(features)
            vectors = embeddings.detach().cpu().numpy().astype(np.float32)
            for idx in range(vectors.shape[0]):
                records.append(
                    {
                        "label": int(batch["label"][idx]),
                        "user_id": str(batch["user_id"][idx]),
                        "impression_id": int(batch["impression_id"][idx]),
                        "variant": str(batch["variant"][idx]),
                        "image_path": str(batch["image_path"][idx]),
                        "embedding": vectors[idx],
                    }
                )
    embeddings_np = np.stack([record["embedding"] for record in records]).astype(np.float32, copy=False)
    denom = np.linalg.norm(embeddings_np, axis=1, keepdims=True).clip(min=1e-12)
    norm_embeddings = (embeddings_np / denom).astype(np.float32, copy=False)
    binary_codes = (embeddings_np >= 0.0).astype(np.uint8, copy=False)
    confidence = np.abs(embeddings_np).astype(np.float32, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=embeddings_np,
        raw_embeddings=embeddings_np,
        norm_embeddings=norm_embeddings,
        binary_codes=binary_codes,
        confidence=confidence,
        labels=np.asarray([record["label"] for record in records], dtype=np.int64),
        user_ids=np.asarray([record["user_id"] for record in records], dtype=np.str_),
        group_ids=np.asarray([record["user_id"] for record in records], dtype=np.str_),
        impression_ids=np.asarray([record["impression_id"] for record in records], dtype=np.int32),
        variants=np.asarray([record["variant"] for record in records], dtype=np.str_),
        paths=np.asarray([record["image_path"] for record in records], dtype=np.str_),
        image_paths=np.asarray([record["image_path"] for record in records], dtype=np.str_),
        eval_beta=np.asarray([float(eval_beta)], dtype=np.float32),
        hash_bit=np.asarray([int(hash_bit)], dtype=np.int32),
    )
    return {
        "path": str(output_path),
        "num_records": int(embeddings_np.shape[0]),
        "embedding_shape": list(embeddings_np.shape),
        "sha256": sha256(output_path),
        "status": "exported",
    }


def sanitize_confidence(confidence: np.ndarray, norm: str = "mean") -> np.ndarray:
    confidence = np.abs(np.asarray(confidence, dtype=np.float32))
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, a_min=EPS, a_max=None)
    if norm == "mean":
        confidence = confidence / (np.mean(confidence) + EPS)
    elif norm != "none":
        raise ValueError(f"unknown confidence norm: {norm}")
    return np.clip(confidence, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def load_embedding_source(group_name: str, embedding_path: Path) -> EmbeddingSource:
    with np.load(embedding_path, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        binary = data["binary_codes"].astype(np.uint8, copy=False) if "binary_codes" in data else (embeddings >= 0.0).astype(np.uint8)
        raw_conf = data["confidence"].astype(np.float32, copy=False) if "confidence" in data else np.abs(embeddings).astype(np.float32)
        labels = data["labels"] if "labels" in data else np.arange(embeddings.shape[0], dtype=np.int64)
        user_ids = data["user_ids"] if "user_ids" in data else labels.astype(np.str_)
        impression_ids = data["impression_ids"] if "impression_ids" in data else np.arange(embeddings.shape[0], dtype=np.int32)
        paths = data["image_paths"] if "image_paths" in data else data["paths"]
        variants = data["variants"] if "variants" in data else np.asarray([""] * embeddings.shape[0], dtype=np.str_)
    records = []
    for idx in range(int(embeddings.shape[0])):
        records.append(
            SimpleNamespace(
                user_id=str(user_ids[idx]),
                impression_id=int(impression_ids[idx]),
                image_path=str(paths[idx]),
                variant=str(variants[idx]),
                embedding=embeddings[idx].astype(np.float32, copy=False),
                norm_embedding=(embeddings[idx] / max(float(np.linalg.norm(embeddings[idx])), 1e-12)).astype(np.float32, copy=False),
                label=int(labels[idx]) if str(labels[idx]).lstrip("-").isdigit() else idx,
            )
        )
    records.sort(key=lambda item: (item.user_id, int(item.impression_id), str(item.image_path)))
    path_to_idx = {str(paths[idx]): idx for idx in range(int(embeddings.shape[0]))}
    grouped: dict[str, list[Any]] = {}
    for record in records:
        grouped.setdefault(record.user_id, []).append(record)
    grouped = {uid: sorted(items, key=lambda item: int(item.impression_id)) for uid, items in sorted(grouped.items()) if len(items) >= 2}
    return EmbeddingSource(
        group_name=group_name,
        embedding_path=embedding_path,
        records=records,
        grouped=grouped,
        binary_map={str(record.image_path): binary[path_to_idx[str(record.image_path)]].astype(np.uint8, copy=False) for record in records},
        confidence_map={str(record.image_path): sanitize_confidence(raw_conf[path_to_idx[str(record.image_path)]], norm="mean") for record in records},
        raw_confidence_map={str(record.image_path): np.abs(raw_conf[path_to_idx[str(record.image_path)]]).astype(np.float32, copy=False) for record in records},
    )


def compute_roc_eer_threshold(positive_distances: np.ndarray, negative_distances: np.ndarray) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": float("nan"), "auc": float("nan"), "eer_threshold": float("nan")}
    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"eer": float(fpr[idx]), "auc": float(auc(fpr, tpr)), "eer_threshold": float(-thresholds[idx])}


def collect_full1024_metrics(source: EmbeddingSource) -> dict[str, float]:
    genuine: list[float] = []
    impostor: list[float] = []
    mismatch_count: np.ndarray | None = None
    pair_count = 0
    enrollment = {uid: source.binary_map[str(items[0].image_path)] for uid, items in source.grouped.items()}
    for target_uid, items in source.grouped.items():
        enroll_bits = enrollment[target_uid]
        if mismatch_count is None:
            mismatch_count = np.zeros(int(enroll_bits.shape[0]), dtype=np.float64)
        for probe in items[1:]:
            probe_bits = source.binary_map[str(probe.image_path)]
            mismatch = enroll_bits != probe_bits
            genuine.append(float(np.mean(mismatch)))
            mismatch_count += mismatch.astype(np.float64)
            pair_count += 1
        for attacker_uid, attacker_items in source.grouped.items():
            if attacker_uid == target_uid:
                continue
            for probe in attacker_items[1:]:
                probe_bits = source.binary_map[str(probe.image_path)]
                impostor.append(float(np.mean(enroll_bits != probe_bits)))
    genuine_np = np.asarray(genuine, dtype=np.float32)
    impostor_np = np.asarray(impostor, dtype=np.float32)
    roc = compute_roc_eer_threshold(genuine_np, impostor_np)
    bits = np.stack([source.binary_map[str(record.image_path)] for record in source.records], axis=0)
    signed = bits.astype(np.float32) * 2.0 - 1.0
    per_bit_mean = np.mean(signed, axis=0)
    flips = (mismatch_count / float(max(pair_count, 1))).astype(np.float32) if mismatch_count is not None else np.asarray([], dtype=np.float32)
    top_count = max(1, int(np.ceil(0.10 * int(flips.size)))) if flips.size else 0
    return {
        "full1024_genuine_mean": float(np.mean(genuine_np)),
        "full1024_impostor_mean": float(np.mean(impostor_np)),
        "full1024_gap": float(np.mean(impostor_np) - np.mean(genuine_np)),
        "full1024_eer": float(roc["eer"]),
        "genuine_p90": float(np.percentile(genuine_np, 90)),
        "genuine_p95": float(np.percentile(genuine_np, 95)),
        "genuine_max": float(np.max(genuine_np)),
        "impostor_p1": float(np.percentile(impostor_np, 1)),
        "impostor_p5": float(np.percentile(impostor_np, 5)),
        "impostor_p10": float(np.percentile(impostor_np, 10)),
        "eer_threshold": float(roc["eer_threshold"]),
        "bit_positive_ratio": float(np.mean(bits)),
        "per_bit_variance_mean": float(np.mean(np.var(signed, axis=0))),
        "bit_balance": float(np.mean(1.0 - np.abs(per_bit_mean))),
        "per_bit_flip_mean": float(np.mean(flips)),
        "per_bit_flip_std": float(np.std(flips)),
        "per_bit_flip_top10_percent_mean": float(np.mean(np.sort(flips)[-top_count:])) if top_count > 0 else float("nan"),
        "num_genuine_pairs": int(genuine_np.size),
        "num_impostor_pairs": int(impostor_np.size),
    }


class GenericArrayCTMBuilder:
    def __init__(
        self,
        source: EmbeddingSource,
        ctm_master_key: str,
        select_bits: int,
        distance_mode: str,
        confidence_power: float,
    ) -> None:
        self.source = source
        self.chaos_master_key = CHAOS_MASTER_KEY
        self.ctm_master_key = ctm_master_key
        self.version_id = VERSION_ID
        self.select_bits = int(select_bits)
        self.distance_mode = str(distance_mode)
        self.confidence_power = float(confidence_power)
        self.sort_indices = True
        self.selector_mode = CTM_SELECTOR_MODE
        self.selector_scores = None
        self.selector_pool_factor = 2.0

    def _base_binary(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        del user_id, version_id, chaos_master_key
        return self.source.binary_map[str(record.image_path)]

    def __call__(self, record, user_id: str, version_id: str, master_key: str):
        del master_key
        binary = self._base_binary(record, user_id, version_id, self.chaos_master_key)
        indices = ctm_hybrid.generate_ctm_key_indices(
            user_id=user_id,
            version_id=version_id,
            total_bits=int(binary.shape[0]),
            select_bits=int(self.select_bits),
            master_key=self.ctm_master_key,
            sort_indices=True,
            selector_mode=self.selector_mode,
            selector_scores=self.selector_scores,
            selector_pool_factor=self.selector_pool_factor,
        )
        selected_bits = binary[indices]
        if self.distance_mode == "hamming":
            return selected_bits
        confidence = self.source.confidence_map[str(record.image_path)][indices]
        if self.confidence_power != 1.0:
            confidence = np.power(np.clip(confidence, a_min=EPS, a_max=None), self.confidence_power)
        return {"bits": selected_bits, "confidence": confidence.astype(np.float32, copy=False)}

    def with_keys(self, chaos_master_key: str, ctm_master_key: str):
        del chaos_master_key
        return GenericArrayCTMBuilder(
            source=self.source,
            ctm_master_key=ctm_master_key,
            select_bits=self.select_bits,
            distance_mode=self.distance_mode,
            confidence_power=self.confidence_power,
        )


def selected_confidence_stats(source: EmbeddingSource, ctm_master_key: str, select_bits: int, confidence_power: float) -> dict[str, float]:
    total = 0.0
    total_sq = 0.0
    count = 0
    for target_uid in source.grouped:
        indices = ctm_hybrid.generate_ctm_key_indices(
            user_id=target_uid,
            version_id=VERSION_ID,
            total_bits=int(next(iter(source.binary_map.values())).shape[0]),
            select_bits=int(select_bits),
            master_key=ctm_master_key,
            sort_indices=True,
            selector_mode=CTM_SELECTOR_MODE,
        )
        for record in source.records:
            conf = source.confidence_map[str(record.image_path)][indices]
            if float(confidence_power) != 1.0:
                conf = np.power(np.clip(conf, a_min=EPS, a_max=None), float(confidence_power))
            total += float(np.sum(conf))
            total_sq += float(np.sum(conf * conf))
            count += int(conf.size)
    if count <= 0:
        return {"selected_confidence_mean": float("nan"), "selected_confidence_std": float("nan")}
    avg = total / float(count)
    var = max(total_sq / float(count) - avg * avg, 0.0)
    return {"selected_confidence_mean": float(avg), "selected_confidence_std": float(math.sqrt(var))}


def evaluate_new_ctm(source: EmbeddingSource, g: int, weighted: bool) -> dict[str, float]:
    rows: list[dict[str, float]] = []
    selected_stats_rows: list[dict[str, float]] = []
    for seed_index in range(NUM_CTM_SEEDS):
        ctm_master_key = f"{CTM_MASTER_KEY_BASE}::{SEED_PREFIX}_{seed_index:03d}"
        builder = GenericArrayCTMBuilder(
            source=source,
            ctm_master_key=ctm_master_key,
            select_bits=int(g),
            distance_mode="confidence_hamming" if weighted else "hamming",
            confidence_power=CONFIDENCE_POWER if weighted else 1.0,
        )
        ctm = ctm_hybrid.evaluate_ctm_one_space(
            grouped=source.grouped,
            builder=builder,
            version_id=VERSION_ID,
            revocation_version_id=REVOCATION_VERSION_ID,
            master_key=CHAOS_MASTER_KEY,
        )
        same = ctm["same_key"]
        unknown = ctm["unknown_key"]
        stolen = ctm["stolen_key"]
        revocation = ctm["revocation"]
        rows.append(
            {
                "ctm_genuine_mean": float(same["positive"]["mean"]),
                "ctm_impostor_mean": float(same["impostor"]["mean"]),
                "ctm_gap": float(same["impostor"]["mean"] - same["positive"]["mean"]),
                "ctm_eer": float(same["eer"]),
                "unknown_key_eer": float(unknown["eer"]),
                "unknown_key_auc": float(unknown["auc"]),
                "stolen_key_eer": float(stolen["eer"]),
                "stolen_key_auc": float(stolen["auc"]),
                "revocation_unlinkability": float(revocation["unlinkability_score"]),
            }
        )
        selected_stats_rows.append(
            selected_confidence_stats(
                source=source,
                ctm_master_key=ctm_master_key,
                select_bits=int(g),
                confidence_power=CONFIDENCE_POWER if weighted else 1.0,
            )
        )

    def avg(key: str) -> float:
        return float(mean([row[key] for row in rows]))

    def avg_sel(key: str) -> float:
        return float(mean([row[key] for row in selected_stats_rows]))

    num_genuine = sum(max(0, len(items) - 1) for items in source.grouped.values())
    num_impostor = sum((len(source.grouped) - 1) * max(0, len(items) - 1) for items in source.grouped.values())
    return {
        "ctm_genuine_mean": avg("ctm_genuine_mean"),
        "ctm_impostor_mean": avg("ctm_impostor_mean"),
        "ctm_gap": avg("ctm_gap"),
        "ctm_eer": avg("ctm_eer"),
        "unknown_key_eer": avg("unknown_key_eer"),
        "unknown_key_auc": avg("unknown_key_auc"),
        "stolen_key_eer": avg("stolen_key_eer"),
        "stolen_key_auc": avg("stolen_key_auc"),
        "revocation_unlinkability": avg("revocation_unlinkability"),
        "selected_confidence_mean": avg_sel("selected_confidence_mean"),
        "selected_confidence_std": avg_sel("selected_confidence_std"),
        "num_genuine_pairs": int(num_genuine),
        "num_impostor_pairs": int(num_impostor),
        "num_ctm_seeds": int(NUM_CTM_SEEDS),
    }


def confidence_stats(source: EmbeddingSource) -> dict[str, float]:
    conf = np.stack([source.raw_confidence_map[str(record.image_path)] for record in source.records], axis=0)
    return {
        "confidence_mean": float(np.mean(conf)),
        "confidence_std": float(np.std(conf)),
        "confidence_min": float(np.min(conf)),
        "confidence_max": float(np.max(conf)),
    }


def final_loss_fields(history: list[dict[str, Any]]) -> dict[str, float]:
    if not history:
        return {
            "loss_total_final": float("nan"),
            "loss_softsame_final": float("nan"),
            "loss_proto_final": float("nan"),
            "loss_anchor_final": float("nan"),
            "loss_bit_balance_final": float("nan"),
            "loss_binary_same_final": float("nan"),
            "gamma_final": float("nan"),
        }
    last = history[-1]
    return {
        "loss_total_final": float(last.get("loss", float("nan"))),
        "loss_softsame_final": float(last.get("soft_same", float("nan"))),
        "loss_proto_final": float(last.get("soft_proto_same", float("nan"))),
        "loss_anchor_final": float(last.get("anchor", float("nan"))),
        "loss_bit_balance_final": float(last.get("balance", float("nan"))),
        "loss_binary_same_final": float(last.get("same", float("nan"))),
        "gamma_final": float(last.get("soft_same_gamma", float("nan"))),
    }


def evaluate_group(cfg: GroupConfig, history: list[dict[str, Any]]) -> dict[str, Any]:
    source = load_embedding_source(cfg.group_name, cfg.embedding_path())
    full = collect_full1024_metrics(source)
    ctm_unweighted = evaluate_new_ctm(source, g=768, weighted=False)
    ctm_weighted = evaluate_new_ctm(source, g=768, weighted=True)
    row: dict[str, Any] = {
        "group_name": cfg.group_name,
        "group_type": cfg.group_type,
        "seed": int(cfg.seed),
        "start_checkpoint": str(cfg.start_checkpoint),
        "config_path": str(cfg.config_path()),
        "checkpoint_path": str(cfg.checkpoint_path() if cfg.group_name != "R0_old_best_raw" else START_CHECKPOINT),
        "embedding_path": str(cfg.embedding_path()),
        "reproduction_type": str(cfg.reproduction_type),
        "status": "ok",
        "notes": str(cfg.notes),
        "use_softsame": bool(cfg.use_softsame),
        "lambda_softsame": float(cfg.lambda_softsame if cfg.use_softsame else 0.0),
        "use_proto": bool(cfg.use_proto),
        "lambda_proto": float(cfg.lambda_proto if cfg.use_proto else 0.0),
        "use_anchor": bool(cfg.use_anchor),
        "lambda_anchor": float(cfg.lambda_anchor if cfg.use_anchor else 0.0),
        "gamma_start": float(cfg.gamma_start),
        "gamma_end": float(cfg.gamma_end),
        "gamma_schedule": str(cfg.gamma_schedule),
        "lr": float(cfg.lr),
        "epochs": int(cfg.epochs),
        "max_train_samples": int(cfg.max_train_samples),
        "batch_size": int(cfg.batch_size),
        **full,
        "ctm_unweighted_genuine_mean": float(ctm_unweighted["ctm_genuine_mean"]),
        "ctm_unweighted_impostor_mean": float(ctm_unweighted["ctm_impostor_mean"]),
        "ctm_unweighted_gap": float(ctm_unweighted["ctm_gap"]),
        "ctm_unweighted_eer": float(ctm_unweighted["ctm_eer"]),
        "ctm_weighted_genuine_mean": float(ctm_weighted["ctm_genuine_mean"]),
        "ctm_weighted_impostor_mean": float(ctm_weighted["ctm_impostor_mean"]),
        "ctm_weighted_gap": float(ctm_weighted["ctm_gap"]),
        "ctm_weighted_eer": float(ctm_weighted["ctm_eer"]),
        "unknown_key_eer": float(ctm_weighted["unknown_key_eer"]),
        "unknown_key_auc": float(ctm_weighted["unknown_key_auc"]),
        "stolen_key_eer": float(ctm_weighted["stolen_key_eer"]),
        "stolen_key_auc": float(ctm_weighted["stolen_key_auc"]),
        "revocation_unlinkability": float(ctm_weighted["revocation_unlinkability"]),
        **confidence_stats(source),
        "selected_confidence_mean": float(ctm_weighted["selected_confidence_mean"]),
        "selected_confidence_std": float(ctm_weighted["selected_confidence_std"]),
        **final_loss_fields(history),
        "pass_reproduce_current_raw": False,
        "degradation_when_removed": float("nan"),
        "delta_stolen_vs_R0_old_best": float("nan"),
        "delta_stolen_vs_R1_full_recipe": float("nan"),
        "delta_full1024_eer_vs_R0_old_best": float("nan"),
        "delta_full1024_eer_vs_R1_full_recipe": float("nan"),
    }
    return row


def failed_group_row(cfg: GroupConfig, error: BaseException) -> dict[str, Any]:
    row = {
        "group_name": cfg.group_name,
        "group_type": cfg.group_type,
        "seed": int(cfg.seed),
        "start_checkpoint": str(cfg.start_checkpoint),
        "config_path": str(cfg.config_path()),
        "checkpoint_path": str(cfg.checkpoint_path()),
        "embedding_path": str(cfg.embedding_path()),
        "reproduction_type": str(cfg.reproduction_type),
        "status": "failed",
        "notes": f"{type(error).__name__}: {error}",
    }
    for key in SUMMARY_FIELDS:
        row.setdefault(key, float("nan"))
    return row


def make_group_configs(args: argparse.Namespace) -> dict[str, GroupConfig]:
    common_notes = (
        "Restricted raw-embedding attribution: no KC-NCT training, no KeyEncoder/NeuralChaosBlock changes, "
        "no hard mining. Historical E3 used an E2 continuation checkpoint and protocol-hardmine terms, so R1 is approximate."
    )
    base = GroupConfig(
        group_name="R1_full_recipe",
        group_type="full_recipe",
        notes=common_notes,
    )
    groups = {
        "R0_old_best_raw": GroupConfig(
            group_name="R0_old_best_raw",
            group_type="known_old_baseline",
            use_softsame=False,
            lambda_softsame=0.0,
            use_proto=False,
            lambda_proto=0.0,
            use_anchor=False,
            lambda_anchor=0.0,
            gamma_start=float("nan"),
            gamma_end=float("nan"),
            gamma_schedule="none",
            lr=0.0,
            epochs=0,
            reproduction_type="known_baseline_plus_recomputed_raw_eval",
            notes="No training; exports and evaluates best_hashing_model.pth under the aligned raw protocol.",
        ),
        "R1_full_recipe": base,
        "R2_no_softsame": GroupConfig(
            **{**asdict(base), "group_name": "R2_no_softsame", "group_type": "ablation_no_softsame", "use_softsame": False, "lambda_softsame": 0.0}
        ),
        "R3_no_proto": GroupConfig(
            **{**asdict(base), "group_name": "R3_no_proto", "group_type": "ablation_no_proto", "use_proto": False, "lambda_proto": 0.0}
        ),
        "R4_no_anchor": GroupConfig(
            **{**asdict(base), "group_name": "R4_no_anchor", "group_type": "ablation_no_anchor", "use_anchor": False, "lambda_anchor": 0.0}
        ),
        "R5_fixed_gamma22": GroupConfig(
            **{
                **asdict(base),
                "group_name": "R5_fixed_gamma22",
                "group_type": "ablation_fixed_gamma22",
                "gamma_start": 22.0,
                "gamma_end": 22.0,
                "gamma_schedule": "fixed",
            }
        ),
        "R6_fixed_gamma28": GroupConfig(
            **{
                **asdict(base),
                "group_name": "R6_fixed_gamma28",
                "group_type": "extended_fixed_gamma28",
                "gamma_start": 28.0,
                "gamma_end": 28.0,
                "gamma_schedule": "fixed",
            }
        ),
        "R7_lr1e6": GroupConfig(
            **{**asdict(base), "group_name": "R7_lr1e6", "group_type": "extended_lr1e6", "lr": 1e-6}
        ),
        "R8_softsame_only": GroupConfig(
            **{
                **asdict(base),
                "group_name": "R8_softsame_only",
                "group_type": "extended_softsame_only",
                "use_proto": False,
                "lambda_proto": 0.0,
                "use_anchor": False,
                "lambda_anchor": 0.0,
                "notes": common_notes + " Base same/diff/quant/balance losses are retained for optimizer stability.",
            }
        ),
        "R9_softsame_proto_no_anchor": GroupConfig(
            **{
                **asdict(base),
                "group_name": "R9_softsame_proto_no_anchor",
                "group_type": "extended_softsame_proto_no_anchor",
                "use_anchor": False,
                "lambda_anchor": 0.0,
            }
        ),
        "R10_proto_anchor_no_softsame": GroupConfig(
            **{
                **asdict(base),
                "group_name": "R10_proto_anchor_no_softsame",
                "group_type": "extended_proto_anchor_no_softsame",
                "use_softsame": False,
                "lambda_softsame": 0.0,
            }
        ),
    }
    for cfg in groups.values():
        if args.epochs is not None and cfg.group_name != "R0_old_best_raw":
            cfg.epochs = int(args.epochs)
        if args.batch_size is not None:
            cfg.batch_size = int(args.batch_size)
        if args.num_workers is not None:
            cfg.num_workers = int(args.num_workers)
        if args.max_train_samples is not None:
            cfg.max_train_samples = int(args.max_train_samples)
        if args.max_batches is not None:
            cfg.max_batches = int(args.max_batches)
        if args.seed is not None:
            cfg.seed = int(args.seed)
    return groups


def selected_group_names(selector: str, groups: dict[str, GroupConfig]) -> list[str]:
    selector = selector.strip()
    if selector == "core":
        return ["R0_old_best_raw", "R1_full_recipe", "R2_no_softsame", "R3_no_proto", "R4_no_anchor", "R5_fixed_gamma22"]
    if selector in {"extended", "all"}:
        return list(groups.keys())
    names = [item.strip() for item in selector.split(",") if item.strip()]
    missing = [name for name in names if name not in groups]
    if missing:
        raise ValueError(f"unknown group(s): {missing}")
    return names


def scan_recipe_sources() -> dict[str, Any]:
    report: dict[str, Any] = {
        "searched_roots": [
            str(BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"),
            str(BIO_ROOT / "chaotic_system_cui_3_v4_from_original"),
            str(BIO_ROOT / "KC-NCT-v5.3-improve"),
        ],
        "target_name": "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7",
        "historical_history_path": str(HISTORICAL_E3_HISTORY),
        "historical_config_found": False,
        "historical_config": {},
        "r1_reproduction_type": "restricted_approximation",
        "restriction_notes": [
            "This WhyImprove run starts from /bio/checkpoints/best_hashing_model.pth as requested.",
            "Historical E3 history says it started from E2, not directly from best_hashing_model.pth.",
            "Historical E3 also includes protocol-hardmine terms; this experiment disables hard mining per request.",
        ],
    }
    if HISTORICAL_E3_HISTORY.exists():
        with open(HISTORICAL_E3_HISTORY, "r", encoding="utf-8") as handle:
            historical = json.load(handle)
        report["historical_config_found"] = True
        report["historical_config"] = historical.get("config", {})
        report["historical_best_loss"] = historical.get("best_loss")
        report["historical_history_epochs"] = len(historical.get("history", []))
    if RAW_ALIGNMENT_JSON.exists():
        with open(RAW_ALIGNMENT_JSON, "r", encoding="utf-8") as handle:
            report["raw_protocol_alignment_excerpt"] = {
                "path": str(RAW_ALIGNMENT_JSON),
                "config": json.load(handle).get("config", {}),
            }
    save_json(report, REPORT_DIR / "recipe_scan_report.json")
    return report


def write_readme() -> None:
    text = f"""# WhyImprove

Raw embedding attribution experiment for the current best protocol-aligned result.

Safety mode:

- Writes are restricted to `{WHY_ROOT}` by `assert_inside_why`.
- Existing source/model/checkpoint directories are read-only inputs.
- KC-NCT is not trained.
- KeyEncoder and NeuralChaosBlock are not modified.
- Hard mining is intentionally disabled.

Main command:

```bash
cd {WHY_ROOT}
python run_why_improve_attribution.py --groups core
```

Outputs:

- `results/why_improve_attribution_summary.csv`
- `results/why_improve_attribution_summary.json`
- `configs/R*.yaml`
- `checkpoints/R*/`
- `embeddings/R*_test_embeddings.npz`
- `reports/*`

Important reproduction note:

The historical E3 recipe was found in:

`{HISTORICAL_E3_HISTORY}`

That history reports an E2 continuation checkpoint and protocol-hardmine terms. This experiment follows the new constraints and starts from `{START_CHECKPOINT}` with hard mining disabled, so `R1_full_recipe` is a restricted approximate reproduction unless explicitly changed later.
"""
    assert_inside_why(README_PATH)
    README_PATH.write_text(text, encoding="utf-8")


def fill_delta_fields(rows: list[dict[str, Any]]) -> None:
    by_name = {row["group_name"]: row for row in rows if row.get("status") == "ok"}
    r0 = by_name.get("R0_old_best_raw")
    r1 = by_name.get("R1_full_recipe")
    r0_stolen = float(KNOWN_BASELINES["R0_old_best_raw"]["new_CTM_weighted_G768_stolen_key_eer"])
    r0_full = float(KNOWN_BASELINES["R0_old_best_raw"]["full1024_eer"])
    r1_stolen = float(r1["stolen_key_eer"]) if r1 else float("nan")
    r1_full = float(r1["full1024_eer"]) if r1 else float("nan")

    for row in rows:
        if row.get("status") != "ok":
            continue
        if row["group_name"] == "R0_old_best_raw":
            row["delta_stolen_vs_R0_old_best"] = 0.0
            row["delta_full1024_eer_vs_R0_old_best"] = 0.0
        else:
            row["delta_stolen_vs_R0_old_best"] = float(row["stolen_key_eer"]) - r0_stolen
            row["delta_full1024_eer_vs_R0_old_best"] = float(row["full1024_eer"]) - r0_full
        row["delta_stolen_vs_R1_full_recipe"] = float(row["stolen_key_eer"]) - r1_stolen if math.isfinite(r1_stolen) else float("nan")
        row["delta_full1024_eer_vs_R1_full_recipe"] = float(row["full1024_eer"]) - r1_full if math.isfinite(r1_full) else float("nan")
        row["degradation_when_removed"] = row["delta_stolen_vs_R1_full_recipe"] if row["group_name"] != "R1_full_recipe" else 0.0

    if r1:
        pass_full = abs(float(r1["full1024_eer"]) - KNOWN_BASELINES["R1_current_raw_embedding_reference"]["full1024_eer"]) <= 0.003
        pass_stolen = abs(float(r1["stolen_key_eer"]) - KNOWN_BASELINES["R1_current_raw_embedding_reference"]["new_CTM_weighted_G768_stolen_key_eer"]) <= 0.003
        r1["pass_reproduce_current_raw"] = bool(pass_full and pass_stolen)


def safe_delta(rows_by_name: dict[str, dict[str, Any]], name: str, metric: str, ref: str = "R1_full_recipe") -> float | None:
    row = rows_by_name.get(name)
    ref_row = rows_by_name.get(ref)
    if not row or not ref_row or row.get("status") != "ok" or ref_row.get("status") != "ok":
        return None
    return float(row[metric]) - float(ref_row[metric])


def build_key_findings(rows: list[dict[str, Any]], recipe_report: dict[str, Any]) -> dict[str, Any]:
    rows_by_name = {row["group_name"]: row for row in rows if row.get("status") == "ok"}
    r0 = rows_by_name.get("R0_old_best_raw")
    r1 = rows_by_name.get("R1_full_recipe")
    r1_pass = bool(r1 and r1.get("pass_reproduce_current_raw"))
    weighted_gains = [
        float(row["ctm_unweighted_eer"]) - float(row["ctm_weighted_eer"])
        for row in rows
        if row.get("status") == "ok"
        and math.isfinite(float(row.get("ctm_unweighted_eer", float("nan"))))
        and math.isfinite(float(row.get("ctm_weighted_eer", float("nan"))))
    ]
    degradation_candidates = []
    for name in ("R2_no_softsame", "R3_no_proto", "R4_no_anchor", "R5_fixed_gamma22", "R6_fixed_gamma28", "R7_lr1e6"):
        delta = safe_delta(rows_by_name, name, "stolen_key_eer")
        if delta is not None:
            degradation_candidates.append((name, delta))
    max_degradation = max(degradation_candidates, key=lambda item: item[1]) if degradation_candidates else None
    likely_source = "inconclusive"
    if r1_pass and max_degradation and max_degradation[1] > 0.005:
        likely_source = f"raw embedding training combination, largest observed removal degradation: {max_degradation[0]}"
    elif recipe_report.get("r1_reproduction_type") == "restricted_approximation":
        likely_source = "approximate only; historical recipe differed by E2 continuation and hardmine terms"
    return {
        "1_r1_reproduced_current_raw": r1_pass,
        "r1_reproduction_status": "success" if r1_pass else "failed_or_approximate",
        "r1_reproduction_type": r1["reproduction_type"] if r1 else "not_run",
        "r0_recomputed_weighted_minus_known_baseline": (
            float(r0["stolen_key_eer"]) - float(KNOWN_BASELINES["R0_old_best_raw"]["new_CTM_weighted_G768_stolen_key_eer"])
            if r0
            else None
        ),
        "2_no_softsame_delta_stolen": safe_delta(rows_by_name, "R2_no_softsame", "stolen_key_eer"),
        "2_no_softsame_delta_full1024": safe_delta(rows_by_name, "R2_no_softsame", "full1024_eer"),
        "3_no_proto_delta_stolen": safe_delta(rows_by_name, "R3_no_proto", "stolen_key_eer"),
        "3_no_proto_delta_full1024": safe_delta(rows_by_name, "R3_no_proto", "full1024_eer"),
        "4_no_anchor_delta_stolen": safe_delta(rows_by_name, "R4_no_anchor", "stolen_key_eer"),
        "4_no_anchor_delta_genuine_p95": safe_delta(rows_by_name, "R4_no_anchor", "genuine_p95"),
        "4_no_anchor_delta_top10_flip": safe_delta(rows_by_name, "R4_no_anchor", "per_bit_flip_top10_percent_mean"),
        "5_fixed_gamma22_delta_stolen": safe_delta(rows_by_name, "R5_fixed_gamma22", "stolen_key_eer"),
        "5_fixed_gamma28_delta_stolen": safe_delta(rows_by_name, "R6_fixed_gamma28", "stolen_key_eer"),
        "6_lr1e6_delta_stolen": safe_delta(rows_by_name, "R7_lr1e6", "stolen_key_eer"),
        "7_ctm_weighted_minus_unweighted_eer_gain_mean": float(mean(weighted_gains)) if weighted_gains else None,
        "8_most_likely_main_gain_source": likely_source,
        "9_supports_gain_from_kcnct_module": False,
        "10_supports_gain_from_raw_embedding_training_strategy": (
            "not_established_by_restricted_R1; supported by the existing current_raw_embedding reference"
            if not r1_pass
            else "yes"
        ),
        "11_next_main_scheme_raw_embedding_plus_confidence_weighted_ctm": (
            "yes_based_on_existing_protocol_alignment; keep attribution caveat until exact recipe is rerun"
            if not r1_pass
            else "yes"
        ),
        "largest_degradation_when_removed": {"group_name": max_degradation[0], "delta_stolen": max_degradation[1]} if max_degradation else None,
        "historical_recipe_warning": recipe_report.get("restriction_notes", []),
    }


def rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    return sorted(ok_rows, key=lambda row: (float(row["stolen_key_eer"]), float(row["full1024_eer"])))


SUMMARY_FIELDS = [
    "group_name",
    "group_type",
    "seed",
    "start_checkpoint",
    "config_path",
    "checkpoint_path",
    "embedding_path",
    "reproduction_type",
    "status",
    "notes",
    "use_softsame",
    "lambda_softsame",
    "use_proto",
    "lambda_proto",
    "use_anchor",
    "lambda_anchor",
    "gamma_start",
    "gamma_end",
    "gamma_schedule",
    "lr",
    "epochs",
    "max_train_samples",
    "batch_size",
    "full1024_genuine_mean",
    "full1024_impostor_mean",
    "full1024_gap",
    "full1024_eer",
    "genuine_p90",
    "genuine_p95",
    "genuine_max",
    "impostor_p1",
    "impostor_p5",
    "impostor_p10",
    "eer_threshold",
    "ctm_unweighted_genuine_mean",
    "ctm_unweighted_impostor_mean",
    "ctm_unweighted_gap",
    "ctm_unweighted_eer",
    "ctm_weighted_genuine_mean",
    "ctm_weighted_impostor_mean",
    "ctm_weighted_gap",
    "ctm_weighted_eer",
    "unknown_key_eer",
    "unknown_key_auc",
    "stolen_key_eer",
    "stolen_key_auc",
    "revocation_unlinkability",
    "bit_positive_ratio",
    "per_bit_variance_mean",
    "bit_balance",
    "per_bit_flip_mean",
    "per_bit_flip_std",
    "per_bit_flip_top10_percent_mean",
    "confidence_mean",
    "confidence_std",
    "confidence_min",
    "confidence_max",
    "selected_confidence_mean",
    "selected_confidence_std",
    "loss_total_final",
    "loss_softsame_final",
    "loss_proto_final",
    "loss_anchor_final",
    "loss_bit_balance_final",
    "loss_binary_same_final",
    "gamma_final",
    "delta_stolen_vs_R0_old_best",
    "delta_stolen_vs_R1_full_recipe",
    "delta_full1024_eer_vs_R0_old_best",
    "delta_full1024_eer_vs_R1_full_recipe",
    "pass_reproduce_current_raw",
    "degradation_when_removed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WhyImprove raw embedding attribution runner.")
    parser.add_argument("--groups", type=str, default="core", help="core, extended/all, or comma-separated group names")
    parser.add_argument("--device", type=str, default="", help="cuda, cpu, or empty for auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    print("WHYIMPROVE MODE: existing source/model/checkpoint directories will not be modified.", flush=True)
    args = parse_args()
    ensure_dirs()
    write_readme()
    recipe_report = scan_recipe_sources()
    groups = make_group_configs(args)
    names = selected_group_names(args.groups, groups)
    for name in names:
        write_simple_yaml(asdict(groups[name]), groups[name].config_path())

    if args.prepare_only:
        print(f"prepared WhyImprove files under {WHY_ROOT}", flush=True)
        return

    if not START_CHECKPOINT.exists():
        candidates = sorted((BIO_ROOT / "checkpoints").glob("**/*.pth"))
        if not candidates:
            raise FileNotFoundError("No .pth checkpoint found under /bio/checkpoints")
        print(f"start checkpoint missing, first candidate found: {candidates[0]}", flush=True)
        for cfg in groups.values():
            cfg.start_checkpoint = str(candidates[0])

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {"configs": [str(groups[name].config_path()) for name in names], "embeddings": [], "checkpoints": []}

    for name in names:
        cfg = groups[name]
        print(f"\n=== {name} ===", flush=True)
        try:
            history: list[dict[str, Any]] = []
            if not args.skip_train:
                history = train_group(cfg, device=device, force=bool(args.force))
            elif cfg.history_json_path().exists():
                with open(cfg.history_json_path(), "r", encoding="utf-8") as handle:
                    history = json.load(handle).get("history", [])

            source_checkpoint = START_CHECKPOINT if name == "R0_old_best_raw" else cfg.checkpoint_path()
            export_summary = export_test_embeddings(
                checkpoint_path=Path(source_checkpoint),
                output_path=cfg.embedding_path(),
                batch_size=int(cfg.batch_size),
                num_workers=int(cfg.num_workers),
            )
            artifacts["embeddings"].append(export_summary)
            if name != "R0_old_best_raw":
                artifacts["checkpoints"].append(str(cfg.checkpoint_path()))

            if args.skip_eval:
                continue
            row = evaluate_group(cfg, history)
            rows.append(row)
            print(
                f"{name}: full1024={row['full1024_eer']:.6f} "
                f"unweighted={row['ctm_unweighted_eer']:.6f} "
                f"weighted/stolen={row['stolen_key_eer']:.6f} "
                f"unknown={row['unknown_key_eer']:.6f}",
                flush=True,
            )
        except Exception as exc:
            rows.append(failed_group_row(cfg, exc))
            print(f"{name} failed: {type(exc).__name__}: {exc}", flush=True)

    if not args.skip_eval:
        fill_delta_fields(rows)
        key_findings = build_key_findings(rows, recipe_report)
        ranked = rank_rows(rows)
        output = {
            "config": {
                "why_root": str(WHY_ROOT),
                "groups": names,
                "ctm_G": 768,
                "confidence_power": CONFIDENCE_POWER,
                "num_ctm_seeds": NUM_CTM_SEEDS,
                "seed_prefix": SEED_PREFIX,
                "selector_mode": CTM_SELECTOR_MODE,
                "start_checkpoint": str(START_CHECKPOINT),
                "mode_note": "existing source/model/checkpoint directories were read-only inputs; writes restricted to WhyImprove",
            },
            "known_baselines": KNOWN_BASELINES,
            "recipe_scan": recipe_report,
            "rows": rows,
            "ranked_by_stolen_key_eer": [
                {
                    "rank": idx + 1,
                    "group_name": row["group_name"],
                    "stolen_key_eer": row["stolen_key_eer"],
                    "full1024_eer": row["full1024_eer"],
                    "ctm_weighted_eer": row["ctm_weighted_eer"],
                    "ctm_unweighted_eer": row["ctm_unweighted_eer"],
                }
                for idx, row in enumerate(ranked)
            ],
            "key_findings": key_findings,
            "artifacts": artifacts,
        }
        write_csv(rows, SUMMARY_CSV, fieldnames=SUMMARY_FIELDS)
        save_json(output, SUMMARY_JSON)

        top3 = ranked[:3]
        largest = key_findings.get("largest_degradation_when_removed")
        print("\nWHYIMPROVE SUMMARY", flush=True)
        print(f"files: {README_PATH}, {SUMMARY_CSV}, {SUMMARY_JSON}", flush=True)
        print(f"R1 reproduced current raw: {key_findings['1_r1_reproduced_current_raw']} ({key_findings['r1_reproduction_status']})", flush=True)
        print("top 3 configs:", flush=True)
        for idx, row in enumerate(top3, start=1):
            print(f"  {idx}. {row['group_name']} stolen={row['stolen_key_eer']:.6f} full1024={row['full1024_eer']:.6f}", flush=True)
        print(f"largest removal degradation: {largest}", flush=True)
        print(f"main gain judgment: {key_findings['8_most_likely_main_gain_source']}", flush=True)
        print("recommend keeping KC-NCT as main scheme: no", flush=True)
        print("recommend raw embedding + new_CTM_weighted as main scheme: yes, subject to R1 reproduction status", flush=True)


if __name__ == "__main__":
    main()
