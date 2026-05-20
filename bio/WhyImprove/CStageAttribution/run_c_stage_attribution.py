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
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from scan_c_stage_recipe import scan_c_stage_recipe


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WHY_ROOT = EXPERIMENT_ROOT.parent
BIO_ROOT = EXPERIMENT_ROOT.parents[1]
REPO_ROOT = BIO_ROOT.parent
DATASET_DIR = BIO_ROOT / "dataProject"
HASH_MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
KCNCT_COMPARE_DIR = BIO_ROOT / "KC-NCT-v5.3-improve" / "KC-NCT+CTMvsRaw+CTM"

for import_path in (
    str(V2_ROOT),
    str(KCNCT_COMPARE_DIR),
    str(REPO_ROOT),
    str(DATASET_DIR),
    str(HASH_MODEL_DIR),
):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from dataset import FingerprintDataset, TEST_DIR, TRAIN_DIR, build_global_id_to_label, get_dataloaders
from model import FingerprintHashNet
from eval import ctm_hybrid


CONFIG_DIR = EXPERIMENT_ROOT / "configs"
CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"
EMBEDDING_DIR = EXPERIMENT_ROOT / "embeddings"
REPORT_DIR = EXPERIMENT_ROOT / "reports"
CACHE_DIR = EXPERIMENT_ROOT / "cache"
RESULT_DIR = EXPERIMENT_ROOT / "results"
SUMMARY_CSV = RESULT_DIR / "c_stage_attribution_summary.csv"
SUMMARY_JSON = RESULT_DIR / "c_stage_attribution_summary.json"
SCAN_JSON = RESULT_DIR / "c_stage_recipe_scan.json"

START_CHECKPOINT = BIO_ROOT / "checkpoints" / "best_hashing_model.pth"
E3_REFERENCE_EMBEDDING = (
    V2_ROOT / "results" / "embeddings" / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7" / "test_embeddings.npz"
)

CHAOS_MASTER_KEY = "chaotic_system_cui_3_v1_kc_nct_v1"
CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
CONFIDENCE_POWER = 2.0
NUM_CTM_SEEDS = 10
SEED_PREFIX = "stability"
CTM_SELECTOR_MODE = "random"
G_BITS = 768
EPS = 1e-6

REPRO_TOLERANCE = 0.003


def assert_inside_experiment(path: Path) -> None:
    resolved = Path(path).resolve()
    root = EXPERIMENT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside CStageAttribution: {resolved}")


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CHECKPOINT_DIR, EMBEDDING_DIR, REPORT_DIR, CACHE_DIR, RESULT_DIR):
        assert_inside_experiment(path)
        path.mkdir(parents=True, exist_ok=True)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float):
        return obj
    return obj


def save_json(obj: Any, path: Path) -> None:
    assert_inside_experiment(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(obj), handle, ensure_ascii=False, indent=2)


def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str] | None = None) -> None:
    assert_inside_experiment(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_config(cfg: "GroupConfig") -> None:
    save_json(asdict(cfg), cfg.config_path())


def build_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model(source_checkpoint: Path, num_classes: int, device: torch.device):
    checkpoint = torch.load(Path(source_checkpoint), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    hash_bit = infer_hash_bit(checkpoint)
    checkpoint_num_classes = infer_num_classes(checkpoint, fallback=num_classes)
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is not None and int(classifier_weight.shape[0]) != int(num_classes):
        state_dict = {key: value for key, value in state_dict.items() if not key.startswith("classifier.")}
        print(
            "reset classifier head: "
            f"checkpoint classes={checkpoint_num_classes}, current classes={num_classes}",
            flush=True,
        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"checkpoint loaded with missing={missing}, unexpected={unexpected}", flush=True)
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


def hard_negative_loss(hash_code: torch.Tensor, labels: torch.Tensor, margin_diff: float, hard_negative_k: int) -> torch.Tensor:
    if int(hard_negative_k) <= 0:
        return hash_code.new_zeros(())
    distances = soft_hamming_distance(hash_code)
    same = labels[:, None] == labels[None, :]
    neg_mask = ~same
    if not torch.any(neg_mask):
        return hash_code.new_zeros(())
    masked = distances.masked_fill(~neg_mask, float("inf"))
    max_k = int(torch.max(torch.sum(neg_mask, dim=1)).item())
    k = min(int(hard_negative_k), max_k)
    if k <= 0:
        return hash_code.new_zeros(())
    values = torch.topk(masked, k=k, dim=1, largest=False).values
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return hash_code.new_zeros(())
    return F.relu(float(margin_diff) - values).mean()


def teacher_pair_distance_losses(
    student_hash: torch.Tensor,
    teacher_hash: torch.Tensor,
    labels: torch.Tensor,
    neg_slack: float,
    pos_slack: float,
    neg_top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    student_dist = soft_hamming_distance(student_hash)
    teacher_dist = soft_hamming_distance(teacher_hash).detach()
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    pos_mask = same & ~eye
    neg_mask = ~same
    pos_loss = F.relu(student_dist[pos_mask] - teacher_dist[pos_mask] - float(pos_slack)).mean() if torch.any(pos_mask) else student_hash.new_zeros(())
    neg_violation = F.relu(teacher_dist - float(neg_slack) - student_dist)
    if not torch.any(neg_mask):
        return pos_loss, student_hash.new_zeros(())
    if int(neg_top_k) > 0:
        masked = neg_violation.masked_fill(~neg_mask, float("-inf"))
        max_k = int(torch.max(torch.sum(neg_mask, dim=1)).item())
        k = min(int(neg_top_k), max_k)
        if k <= 0:
            neg_loss = student_hash.new_zeros(())
        else:
            values = torch.topk(masked, k=k, dim=1, largest=True).values
            values = values[torch.isfinite(values)]
            values = values[values > 0]
            neg_loss = values.mean() if values.numel() > 0 else student_hash.new_zeros(())
    else:
        values = neg_violation[neg_mask]
        neg_loss = values.mean() if values.numel() > 0 else student_hash.new_zeros(())
    return pos_loss, neg_loss


def prebinary_margin_loss(z_prebinary: torch.Tensor, margin: float) -> torch.Tensor:
    penalty = F.relu(float(margin) - torch.abs(z_prebinary))
    return torch.mean(penalty**2)


def bit_balance_loss(hash_code: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.mean(hash_code, dim=0) ** 2)


def quantization_loss(hash_code: torch.Tensor) -> torch.Tensor:
    return torch.mean((torch.abs(hash_code) - 1.0) ** 2)


def beta_for_epoch(epoch: int, epochs: int, beta_start: float, beta_end: float) -> float:
    if int(epochs) <= 1:
        return float(beta_end)
    ratio = float(epoch - 1) / float(epochs - 1)
    return float(beta_start + (beta_end - beta_start) * ratio)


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


def selected_soft_weighted_distance(hash_a: torch.Tensor, hash_b: torch.Tensor, bit_indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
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
            raise ValueError("protocol teacher enroll requires a teacher model")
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
    dist = selected_soft_weighted_distance(hash_a=hash_a, hash_b=hash_b, bit_indices=indices, weights=weights)
    target = torch.maximum(torch.full_like(dist, float(margin)), reference + float(reference_uplift))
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


@dataclass
class GroupConfig:
    group_name: str
    group_type: str
    seed: int = 44
    start_checkpoint: str = ""
    start_checkpoint_type: str = "none"
    checkpoint_path_override: str = ""
    embedding_path_override: str = ""
    reproduction_type: str = "not_applicable"
    reproduction_status: str = "not_applicable"
    status: str = "pending"
    notes: str = ""
    train: bool = False
    use_softsame: bool = False
    lambda_softsame: float = 0.0
    use_proto: bool = False
    lambda_proto: float = 0.0
    use_anchor: bool = False
    lambda_anchor: float = 0.0
    use_protocol_hardmine: bool = False
    lambda_protocol_hardmine: float = 0.0
    lambda_protocol_pair_anchor: float = 0.0
    hardmine_mode: str = "none"
    mined_pairs: str = ""
    protocol_batch_size: int = 32
    protocol_hard_margin: float = 0.3
    protocol_reference_uplift: float = 0.0
    protocol_beta: float = 8.0
    protocol_teacher_enroll: bool = True
    gamma_start: float = float("nan")
    gamma_end: float = float("nan")
    gamma_schedule: str = "none"
    lr: float = 0.0
    epochs: int = 0
    max_train_samples: int = 0
    max_batches: int = 0
    max_mined_pairs: int = 0
    batch_size: int = 64
    num_workers: int = 4
    weight_decay: float = 1e-5
    beta_start: float = 31.0
    beta_end: float = 31.0
    lambda_cls: float = 0.0
    lambda_same: float = 0.02
    lambda_diff: float = 1.10
    lambda_hard_diff: float = 0.0
    lambda_teacher_neg: float = 0.0
    lambda_teacher_pos: float = 0.0
    lambda_quant: float = 0.005
    lambda_balance: float = 0.005
    lambda_margin: float = 0.005
    margin_diff: float = 0.50
    hard_margin_diff: float = 0.0
    hard_negative_k: int = 4
    teacher_neg_slack: float = 0.0
    teacher_pos_slack: float = 0.02
    teacher_neg_top_k: int = 0
    prebinary_margin: float = 0.15
    grad_clip_norm: float = 5.0

    def checkpoint_dir(self) -> Path:
        return CHECKPOINT_DIR / self.group_name

    def checkpoint_path(self) -> Path:
        if self.checkpoint_path_override:
            return Path(self.checkpoint_path_override)
        return self.checkpoint_dir() / f"{self.group_name}_best.pth"

    def last_checkpoint_path(self) -> Path:
        return self.checkpoint_dir() / f"{self.group_name}_last.pth"

    def history_json_path(self) -> Path:
        return REPORT_DIR / f"{self.group_name}_history.json"

    def history_csv_path(self) -> Path:
        return REPORT_DIR / f"{self.group_name}_history.csv"

    def config_path(self) -> Path:
        return CONFIG_DIR / f"{self.group_name}.json"

    def embedding_path(self) -> Path:
        if self.embedding_path_override:
            return Path(self.embedding_path_override)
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


def export_test_embeddings(checkpoint_path: Path, output_path: Path, batch_size: int, num_workers: int, force: bool = False) -> dict[str, Any]:
    if output_path.exists() and not force:
        with np.load(output_path, allow_pickle=False) as data:
            emb_key = "embeddings" if "embeddings" in data else "raw_embeddings"
            return {
                "path": str(output_path),
                "num_records": int(data[emb_key].shape[0]),
                "embedding_shape": list(data[emb_key].shape),
                "sha256": sha256(output_path),
                "status": "exists",
            }
    assert_inside_experiment(output_path)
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
        eval_beta=np.asarray([31.0], dtype=np.float32),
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
        embeddings = data["embeddings"].astype(np.float32, copy=False) if "embeddings" in data else data["raw_embeddings"].astype(np.float32, copy=False)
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
    def __init__(self, source: EmbeddingSource, ctm_master_key: str, select_bits: int, distance_mode: str, confidence_power: float) -> None:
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
            "loss_protocol_hardmine_final": float("nan"),
            "loss_protocol_pair_anchor_final": float("nan"),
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
        "loss_protocol_hardmine_final": float(last.get("protocol_hard", float("nan"))),
        "loss_protocol_pair_anchor_final": float(last.get("protocol_pair_anchor", float("nan"))),
        "loss_bit_balance_final": float(last.get("balance", float("nan"))),
        "loss_binary_same_final": float(last.get("same", float("nan"))),
        "gamma_final": float(last.get("soft_same_gamma", float("nan"))),
    }


def train_group(cfg: GroupConfig, device: torch.device, force: bool = False) -> list[dict[str, Any]]:
    if cfg.checkpoint_path().exists() and cfg.history_json_path().exists() and not force:
        with open(cfg.history_json_path(), "r", encoding="utf-8") as handle:
            cached_history = list(json.load(handle).get("history", []))
        if len(cached_history) >= int(cfg.epochs):
            return cached_history
        print(
            f"{cfg.group_name}: cached history has {len(cached_history)}/{int(cfg.epochs)} epochs; retraining group.",
            flush=True,
        )

    set_seed(int(cfg.seed))
    train_loader, _, num_classes = get_dataloaders(batch_size=int(cfg.batch_size))
    model, source_payload, hash_bit, checkpoint_num_classes = load_model(Path(cfg.start_checkpoint), num_classes, device)

    hardmine_enabled = bool(cfg.use_protocol_hardmine) and (
        float(cfg.lambda_protocol_hardmine) > 0.0 or float(cfg.lambda_protocol_pair_anchor) > 0.0
    )
    needs_teacher = (
        (bool(cfg.use_anchor) and float(cfg.lambda_anchor) > 0.0)
        or float(cfg.lambda_teacher_neg) > 0.0
        or float(cfg.lambda_teacher_pos) > 0.0
        or (hardmine_enabled and (float(cfg.lambda_protocol_pair_anchor) > 0.0 or bool(cfg.protocol_teacher_enroll)))
    )
    teacher_model = None
    if needs_teacher:
        teacher_model, _, _, _ = load_model(Path(cfg.start_checkpoint), num_classes, device)
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)

    pair_loader = None
    pair_iter = None
    pair_dataset_len = 0
    if hardmine_enabled:
        pair_dataset = MinedProtocolPairDataset(Path(cfg.mined_pairs), max_pairs=int(cfg.max_mined_pairs), seed=int(cfg.seed))
        pair_dataset_len = int(len(pair_dataset))
        pair_loader = DataLoader(
            pair_dataset,
            batch_size=int(cfg.protocol_batch_size),
            shuffle=True,
            num_workers=int(cfg.num_workers),
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )
        if len(pair_loader) <= 0:
            raise RuntimeError("protocol pair loader is empty")
        pair_iter = iter(pair_loader)

    optimizer = optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(cfg.epochs), 1))
    best_loss = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, int(cfg.epochs) + 1):
        start = time.time()
        beta = beta_for_epoch(epoch, int(cfg.epochs), float(cfg.beta_start), float(cfg.beta_end))
        soft_same_gamma = beta_for_epoch(epoch, int(cfg.epochs), float(cfg.gamma_start), float(cfg.gamma_end))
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
            if int(cfg.max_batches) > 0 and batch_index > int(cfg.max_batches):
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            z_prebinary, hash_code, logits = forward_prebinary(model, images, beta=beta)
            loss_cls = F.cross_entropy(logits, labels)
            loss_same, loss_diff = pair_losses(hash_code, labels, margin_diff=float(cfg.margin_diff))
            loss_soft_same = prebinary_soft_same_key_loss(z_prebinary=z_prebinary, labels=labels, gamma=float(soft_same_gamma))
            loss_soft_proto_same = prebinary_soft_prototype_loss(z_prebinary=z_prebinary, labels=labels, gamma=float(soft_same_gamma))
            hard_margin = float(cfg.hard_margin_diff) if float(cfg.hard_margin_diff) > 0.0 else float(cfg.margin_diff)
            loss_hard_diff = hard_negative_loss(
                hash_code,
                labels,
                margin_diff=hard_margin,
                hard_negative_k=int(cfg.hard_negative_k),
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
                    neg_slack=float(cfg.teacher_neg_slack),
                    pos_slack=float(cfg.teacher_pos_slack),
                    neg_top_k=int(cfg.teacher_neg_top_k),
                )

            if hardmine_enabled:
                assert pair_iter is not None and pair_loader is not None
                try:
                    pair_batch = next(pair_iter)
                except StopIteration:
                    pair_iter = iter(pair_loader)
                    pair_batch = next(pair_iter)
                protocol_beta = float(cfg.protocol_beta) if float(cfg.protocol_beta) > 0.0 else float(beta)
                loss_protocol_hard, protocol_dist, loss_protocol_pair_anchor = protocol_hardmine_loss(
                    model=model,
                    teacher_model=teacher_model,
                    pair_batch=pair_batch,
                    beta=protocol_beta,
                    margin=float(cfg.protocol_hard_margin),
                    reference_uplift=float(cfg.protocol_reference_uplift),
                    teacher_enroll=bool(cfg.protocol_teacher_enroll),
                    device=device,
                )
            else:
                loss_protocol_hard = hash_code.new_zeros(())
                loss_protocol_pair_anchor = hash_code.new_zeros(())
                protocol_dist = hash_code.new_zeros((1,))

            loss_quant = quantization_loss(hash_code)
            loss_balance = bit_balance_loss(hash_code)
            loss_margin = prebinary_margin_loss(z_prebinary, margin=float(cfg.prebinary_margin))
            loss = (
                float(cfg.lambda_cls) * loss_cls
                + float(cfg.lambda_same) * loss_same
                + float(cfg.lambda_diff) * loss_diff
                + float(cfg.lambda_hard_diff) * loss_hard_diff
                + (float(cfg.lambda_anchor) if cfg.use_anchor else 0.0) * loss_anchor
                + float(cfg.lambda_teacher_neg) * loss_teacher_neg
                + float(cfg.lambda_teacher_pos) * loss_teacher_pos
                + (float(cfg.lambda_protocol_hardmine) if hardmine_enabled else 0.0) * loss_protocol_hard
                + (float(cfg.lambda_protocol_pair_anchor) if hardmine_enabled else 0.0) * loss_protocol_pair_anchor
                + (float(cfg.lambda_softsame) if cfg.use_softsame else 0.0) * loss_soft_same
                + (float(cfg.lambda_proto) if cfg.use_proto else 0.0) * loss_soft_proto_same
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
        denom = max(float(running["batches"]), 1.0)
        row = {
            "epoch": int(epoch),
            "beta": float(beta),
            "protocol_beta": float(cfg.protocol_beta) if float(cfg.protocol_beta) > 0.0 else float(beta),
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
            "checkpoint_num_classes": int(checkpoint_num_classes),
            "num_mined_pairs_loaded": int(pair_dataset_len),
            "source_checkpoint_payload_keys": sorted(source_payload.keys()) if isinstance(source_payload, dict) else [],
            "history": history,
            "c_stage_attribution": {
                "writes_only_under": str(EXPERIMENT_ROOT),
                "no_kcnct_training": True,
                "raw_embedding_binary": "embedding>=0",
                "raw_embedding_confidence": "abs(embedding)",
            },
        }
        assert_inside_experiment(cfg.last_checkpoint_path())
        cfg.last_checkpoint_path().parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cfg.last_checkpoint_path())
        if row["loss"] < best_loss:
            best_loss = float(row["loss"])
            assert_inside_experiment(cfg.checkpoint_path())
            torch.save(payload, cfg.checkpoint_path())
        save_json({"config": asdict(cfg), "best_loss": best_loss, "history": history}, cfg.history_json_path())
        write_csv(history, cfg.history_csv_path())
        print(
            f"{cfg.group_name} epoch {epoch:03d}/{int(cfg.epochs):03d} "
            f"loss={row['loss']:.6f} same={row['same']:.6f} diff={row['diff']:.6f} "
            f"protocol={row['protocol_hard']:.6f} pair_anchor={row['protocol_pair_anchor']:.6f} "
            f"soft={row['soft_same']:.6f} proto={row['soft_proto_same']:.6f} "
            f"anchor={row['anchor']:.6f} gamma={soft_same_gamma:.2f}",
            flush=True,
        )
    return history


def evaluate_group(cfg: GroupConfig, history: list[dict[str, Any]]) -> dict[str, Any]:
    source = load_embedding_source(cfg.group_name, cfg.embedding_path())
    full = collect_full1024_metrics(source)
    ctm_unweighted = evaluate_new_ctm(source, g=G_BITS, weighted=False)
    ctm_weighted = evaluate_new_ctm(source, g=G_BITS, weighted=True)
    row: dict[str, Any] = {
        "group_name": cfg.group_name,
        "group_type": cfg.group_type,
        "seed": int(cfg.seed),
        "start_checkpoint": str(cfg.start_checkpoint),
        "start_checkpoint_type": str(cfg.start_checkpoint_type),
        "config_path": str(cfg.config_path()),
        "checkpoint_path": str(cfg.checkpoint_path()),
        "embedding_path": str(cfg.embedding_path()),
        "reproduction_type": str(cfg.reproduction_type),
        "reproduction_status": str(cfg.reproduction_status),
        "status": "ok",
        "notes": str(cfg.notes),
        "use_softsame": bool(cfg.use_softsame),
        "lambda_softsame": float(cfg.lambda_softsame if cfg.use_softsame else 0.0),
        "use_proto": bool(cfg.use_proto),
        "lambda_proto": float(cfg.lambda_proto if cfg.use_proto else 0.0),
        "use_anchor": bool(cfg.use_anchor),
        "lambda_anchor": float(cfg.lambda_anchor if cfg.use_anchor else 0.0),
        "use_protocol_hardmine": bool(cfg.use_protocol_hardmine),
        "lambda_protocol_hardmine": float(cfg.lambda_protocol_hardmine if cfg.use_protocol_hardmine else 0.0),
        "lambda_protocol_pair_anchor": float(cfg.lambda_protocol_pair_anchor if cfg.use_protocol_hardmine else 0.0),
        "hardmine_mode": str(cfg.hardmine_mode),
        "gamma_start": float(cfg.gamma_start),
        "gamma_end": float(cfg.gamma_end),
        "gamma_schedule": str(cfg.gamma_schedule),
        "lr": float(cfg.lr),
        "epochs": int(cfg.epochs),
        "max_train_samples": int(cfg.max_train_samples),
        "batch_size": int(cfg.batch_size),
        "protocol_batch_size": int(cfg.protocol_batch_size),
        "num_records": int(len(source.records)),
        "num_users": int(len(source.grouped)),
        "G": int(G_BITS),
        "confidence_power": float(CONFIDENCE_POWER),
        "num_ctm_seeds": int(NUM_CTM_SEEDS),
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
        "delta_stolen_vs_old_best": float("nan"),
        "delta_stolen_vs_C_source": float("nan"),
        "delta_stolen_vs_C": float("nan"),
        "delta_stolen_vs_D": float("nan"),
        "delta_stolen_vs_D_continue": float("nan"),
        "delta_stolen_vs_E1": float("nan"),
        "delta_stolen_vs_E2": float("nan"),
        "delta_stolen_vs_E3": float("nan"),
        "delta_full1024_vs_old_best": float("nan"),
        "delta_full1024_vs_C_source": float("nan"),
        "delta_full1024_vs_C": float("nan"),
        "delta_full1024_vs_D": float("nan"),
        "delta_full1024_vs_D_continue": float("nan"),
        "delta_full1024_vs_E1": float("nan"),
        "delta_full1024_vs_E2": float("nan"),
        "delta_full1024_vs_E3": float("nan"),
    }
    return row


def failed_group_row(cfg: GroupConfig, error: BaseException) -> dict[str, Any]:
    row = {
        "group_name": cfg.group_name,
        "group_type": cfg.group_type,
        "seed": int(cfg.seed),
        "start_checkpoint": str(cfg.start_checkpoint),
        "start_checkpoint_type": str(cfg.start_checkpoint_type),
        "config_path": str(cfg.config_path()),
        "checkpoint_path": str(cfg.checkpoint_path()),
        "embedding_path": str(cfg.embedding_path()),
        "reproduction_type": str(cfg.reproduction_type),
        "reproduction_status": "failed",
        "status": "failed",
        "notes": f"{type(error).__name__}: {error}",
    }
    for field in SUMMARY_FIELDS:
        row.setdefault(field, float("nan"))
    return row


def skipped_group_row(group_name: str, group_type: str, notes: str) -> dict[str, Any]:
    row = {
        "group_name": group_name,
        "group_type": group_type,
        "seed": 44,
        "start_checkpoint": "",
        "start_checkpoint_type": "none",
        "config_path": "",
        "checkpoint_path": "",
        "embedding_path": "",
        "reproduction_type": "skipped",
        "reproduction_status": "skipped",
        "status": "skipped",
        "notes": notes,
    }
    for field in SUMMARY_FIELDS:
        row.setdefault(field, float("nan"))
    return row


def cfg_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def cfg_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def make_stage_training_config(
    scan: dict[str, Any],
    stage: str,
    start_checkpoint: str,
    start_checkpoint_type: str,
    group_name: str,
    group_type: str,
    notes: str,
) -> GroupConfig:
    if stage not in {"C", "C_SOURCE"}:
        raise ValueError(f"unknown stage: {stage}")
    hist_key = "historical_C_source_config" if stage == "C_SOURCE" else "historical_C_config"
    hist = scan.get(hist_key, {}) if isinstance(scan.get(hist_key), dict) else {}
    return GroupConfig(
        group_name=group_name,
        group_type=group_type,
        seed=cfg_int(hist.get("seed"), 44),
        start_checkpoint=str(start_checkpoint),
        start_checkpoint_type=start_checkpoint_type,
        reproduction_type=f"exact_historical_{stage}_recipe",
        notes=notes,
        train=True,
        use_softsame=cfg_float(hist.get("lambda_soft_same"), 0.0) > 0.0,
        lambda_softsame=cfg_float(hist.get("lambda_soft_same"), 0.0),
        use_proto=cfg_float(hist.get("lambda_soft_proto_same"), 0.0) > 0.0,
        lambda_proto=cfg_float(hist.get("lambda_soft_proto_same"), 0.0),
        use_anchor=cfg_float(hist.get("lambda_anchor"), 0.0) > 0.0,
        lambda_anchor=cfg_float(hist.get("lambda_anchor"), 0.0),
        use_protocol_hardmine=(
            cfg_float(hist.get("lambda_protocol_hard"), 0.0) > 0.0
            or cfg_float(hist.get("lambda_protocol_pair_anchor"), 0.0) > 0.0
        ),
        lambda_protocol_hardmine=cfg_float(hist.get("lambda_protocol_hard"), 0.0),
        lambda_protocol_pair_anchor=cfg_float(hist.get("lambda_protocol_pair_anchor"), 0.0),
        hardmine_mode="protocol_hard_pairs_G768_p2_s8_top24",
        mined_pairs=str(scan.get("C_hardmine_pairs") or scan.get("protocol_hard_pairs") or hist.get("mined_pairs") or ""),
        protocol_batch_size=cfg_int(hist.get("protocol_batch_size"), 32),
        protocol_hard_margin=cfg_float(hist.get("protocol_hard_margin"), 0.3),
        protocol_reference_uplift=cfg_float(hist.get("protocol_reference_uplift"), 0.0),
        protocol_beta=cfg_float(hist.get("protocol_beta"), 8.0),
        protocol_teacher_enroll=bool(hist.get("protocol_teacher_enroll", True)),
        gamma_start=cfg_float(hist.get("soft_same_gamma_start"), 6.0),
        gamma_end=cfg_float(hist.get("soft_same_gamma_end"), 12.0),
        gamma_schedule="linear" if hist.get("soft_same_gamma_start") != hist.get("soft_same_gamma_end") else "fixed",
        lr=cfg_float(hist.get("learning_rate"), 5e-7),
        epochs=cfg_int(hist.get("epochs"), 3),
        max_batches=cfg_int(hist.get("max_batches"), 0),
        max_mined_pairs=cfg_int(hist.get("max_mined_pairs"), 0),
        batch_size=cfg_int(hist.get("batch_size"), 64),
        num_workers=cfg_int(hist.get("num_workers"), 4),
        weight_decay=cfg_float(hist.get("weight_decay"), 1e-5),
        beta_start=cfg_float(hist.get("beta_start"), 31.0),
        beta_end=cfg_float(hist.get("beta_end"), 31.0),
        lambda_cls=cfg_float(hist.get("lambda_cls"), 0.0),
        lambda_same=cfg_float(hist.get("lambda_same"), 0.02),
        lambda_diff=cfg_float(hist.get("lambda_diff"), 1.1),
        lambda_hard_diff=cfg_float(hist.get("lambda_hard_diff"), 0.0),
        lambda_teacher_neg=cfg_float(hist.get("lambda_teacher_neg"), 0.0),
        lambda_teacher_pos=cfg_float(hist.get("lambda_teacher_pos"), 0.0),
        lambda_quant=cfg_float(hist.get("lambda_quant"), 0.005),
        lambda_balance=cfg_float(hist.get("lambda_balance"), 0.005),
        lambda_margin=cfg_float(hist.get("lambda_margin"), 0.005),
        margin_diff=cfg_float(hist.get("margin_diff"), 0.5),
        hard_margin_diff=cfg_float(hist.get("hard_margin_diff"), 0.0),
        hard_negative_k=cfg_int(hist.get("hard_negative_k"), 4),
        teacher_neg_slack=cfg_float(hist.get("teacher_neg_slack"), 0.0),
        teacher_pos_slack=cfg_float(hist.get("teacher_pos_slack"), 0.02),
        teacher_neg_top_k=cfg_int(hist.get("teacher_neg_top_k"), 0),
        prebinary_margin=cfg_float(hist.get("prebinary_margin"), 0.15),
        grad_clip_norm=cfg_float(hist.get("grad_clip_norm"), 5.0),
    )


def build_group_configs(scan: dict[str, Any], args: argparse.Namespace) -> dict[str, GroupConfig]:
    c_source_checkpoint = str(scan.get("historical_C_source_checkpoint_resolved_allowed") or "")
    c_source_embedding = str(scan.get("historical_C_source_embedding") or "")
    c_checkpoint = str(scan.get("historical_C_checkpoint") or "")
    c_embedding = str(scan.get("historical_C_embedding") or "")
    d_checkpoint = str(scan.get("historical_D_checkpoint") or "")
    d_embedding = str(scan.get("historical_D_embedding") or "")
    d_continue_checkpoint = str(scan.get("historical_D_continue_checkpoint") or "")
    d_continue_embedding = str(scan.get("historical_D_continue_embedding") or "")
    e1_checkpoint = str(scan.get("historical_E1_checkpoint") or "")
    e2_checkpoint = str(scan.get("historical_E2_checkpoint") or "")
    e3_checkpoint = str(scan.get("historical_E3_checkpoint") or "")
    e1_embedding = str(scan.get("historical_E1_embedding") or "")
    e2_embedding = str(scan.get("historical_E2_embedding") or "")
    e3_embedding = str(scan.get("historical_E3_embedding") or "")

    groups: dict[str, GroupConfig] = {
        "S0_old_best_eval": GroupConfig(
            group_name="S0_old_best_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=str(START_CHECKPOINT),
            start_checkpoint_type="old_best_checkpoint",
            checkpoint_path_override=str(START_CHECKPOINT),
            reproduction_type="reference_eval",
            notes="No training; evaluates /bio/checkpoints/best_hashing_model.pth.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        ),
        "S7_historical_E3_eval": GroupConfig(
            group_name="S7_historical_E3_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint="",
            start_checkpoint_type="historical_embedding",
            checkpoint_path_override=e3_checkpoint,
            embedding_path_override=e3_embedding or str(E3_REFERENCE_EMBEDDING),
            reproduction_type="reference_eval",
            notes="No training; evaluates historical E3/current raw embedding reference.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        ),
    }
    if c_source_checkpoint or c_source_embedding:
        source_is_old_best = bool(scan.get("historical_C_source_is_old_best"))
        groups["S1_historical_C_source_eval"] = GroupConfig(
            group_name="S1_historical_C_source_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=c_source_checkpoint if not source_is_old_best else str(START_CHECKPOINT),
            start_checkpoint_type="historical_C_source_checkpoint" if not source_is_old_best else "old_best_checkpoint",
            checkpoint_path_override=c_source_checkpoint if not source_is_old_best else str(START_CHECKPOINT),
            embedding_path_override="" if source_is_old_best else c_source_embedding,
            reproduction_type="reference_eval",
            notes="No training; evaluates C source raw embedding." if not source_is_old_best else "C source is old best; this is equivalent to S0.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )
    if c_checkpoint or c_embedding:
        groups["S2_historical_C_eval"] = GroupConfig(
            group_name="S2_historical_C_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=c_checkpoint,
            start_checkpoint_type="historical_C_checkpoint",
            checkpoint_path_override=c_checkpoint,
            embedding_path_override=c_embedding,
            reproduction_type="reference_eval",
            notes="No training; evaluates historical C raw embedding.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )
    if d_checkpoint or d_embedding:
        groups["S3_historical_D_eval"] = GroupConfig(
            group_name="S3_historical_D_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=d_checkpoint,
            start_checkpoint_type="historical_D_checkpoint",
            checkpoint_path_override=d_checkpoint,
            embedding_path_override=d_embedding,
            reproduction_type="reference_eval",
            notes="No training; evaluates historical D source / D_l100 raw embedding.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )
    if d_continue_checkpoint or d_continue_embedding:
        groups["S4_historical_D_continue_eval"] = GroupConfig(
            group_name="S4_historical_D_continue_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=d_continue_checkpoint,
            start_checkpoint_type="historical_D_continue_checkpoint",
            checkpoint_path_override=d_continue_checkpoint,
            embedding_path_override=d_continue_embedding,
            reproduction_type="reference_eval",
            notes="No training; evaluates historical D-continue raw embedding.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )
    if e1_checkpoint:
        groups["S5_historical_E1_eval"] = GroupConfig(
            group_name="S5_historical_E1_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=e1_checkpoint,
            start_checkpoint_type="historical_E1_checkpoint",
            checkpoint_path_override=e1_checkpoint,
            embedding_path_override=e1_embedding,
            reproduction_type="reference_eval",
            notes="No training; evaluates historical E1 raw embedding.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )
    if e2_checkpoint:
        groups["S6_historical_E2_eval"] = GroupConfig(
            group_name="S6_historical_E2_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=e2_checkpoint,
            start_checkpoint_type="historical_E2_checkpoint",
            checkpoint_path_override=e2_checkpoint,
            embedding_path_override=e2_embedding,
            reproduction_type="reference_eval",
            notes="No training; evaluates historical E2 raw embedding.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )

    if c_source_checkpoint:
        t1 = make_stage_training_config(
            scan,
            "C",
            c_source_checkpoint,
            "historical_C_source_checkpoint",
            "T1_exact_C_from_true_source",
            "train_reproduction",
            "Historical C recipe started from its true source checkpoint.",
        )
        t2 = make_stage_training_config(
            scan,
            "C",
            str(START_CHECKPOINT),
            "old_best_checkpoint",
            "T2_C_from_old_best_exact_recipe",
            "train_core_ablation",
            "Historical C recipe but started directly from old best.",
        )
        t2.reproduction_type = "start_checkpoint_ablation"
        t_groups: list[GroupConfig] = [t1, t2]

        t3 = make_stage_training_config(scan, "C", c_source_checkpoint, "historical_C_source_checkpoint", "T3_C_from_true_source_no_softsame", "train_c_ablation", "C recipe with lambda_soft_same=0.")
        t3.use_softsame = False
        t3.lambda_softsame = 0.0
        t3.reproduction_type = "c_ablation_no_softsame"
        t_groups.append(t3)
        t4 = make_stage_training_config(scan, "C", c_source_checkpoint, "historical_C_source_checkpoint", "T4_C_from_true_source_no_anchor", "train_c_ablation", "C recipe with lambda_anchor=0.")
        t4.use_anchor = False
        t4.lambda_anchor = 0.0
        t4.reproduction_type = "c_ablation_no_anchor"
        t_groups.append(t4)
        t5 = make_stage_training_config(scan, "C", c_source_checkpoint, "historical_C_source_checkpoint", "T5_C_from_true_source_fixed_gamma6", "train_c_ablation", "C recipe with gamma fixed at 6.")
        t5.gamma_start = 6.0
        t5.gamma_end = 6.0
        t5.gamma_schedule = "fixed"
        t5.reproduction_type = "c_ablation_fixed_gamma6"
        t_groups.append(t5)
        t6 = make_stage_training_config(scan, "C", c_source_checkpoint, "historical_C_source_checkpoint", "T6_C_from_true_source_fixed_gamma12", "train_c_ablation", "C recipe with gamma fixed at 12.")
        t6.gamma_start = 12.0
        t6.gamma_end = 12.0
        t6.gamma_schedule = "fixed"
        t6.reproduction_type = "c_ablation_fixed_gamma12"
        t_groups.append(t6)
        if cfg_float(scan.get("C_lambda_soft_proto_same"), 0.0) > 0.0:
            t7 = make_stage_training_config(scan, "C", c_source_checkpoint, "historical_C_source_checkpoint", "T7_C_from_true_source_no_proto", "train_c_ablation", "C recipe with lambda_soft_proto_same=0.")
            t7.use_proto = False
            t7.lambda_proto = 0.0
            t7.reproduction_type = "c_ablation_no_proto"
            t_groups.append(t7)
        if bool(scan.get("C_uses_protocol_hardmine")):
            t8 = make_stage_training_config(scan, "C", c_source_checkpoint, "historical_C_source_checkpoint", "T8_C_from_true_source_no_hardmine", "train_c_ablation", "C recipe with protocol-hardmine and protocol pair anchor disabled.")
            t8.use_protocol_hardmine = False
            t8.lambda_protocol_hardmine = 0.0
            t8.lambda_protocol_pair_anchor = 0.0
            t8.hardmine_mode = "disabled"
            t8.reproduction_type = "c_ablation_no_hardmine"
            t_groups.append(t8)
        groups.update({cfg.group_name: cfg for cfg in t_groups})

    if c_source_checkpoint and not scan.get("historical_C_source_is_old_best"):
        groups["U1_C_source_eval"] = GroupConfig(
            group_name="U1_C_source_eval",
            group_type="reference_no_train",
            seed=int(args.seed),
            start_checkpoint=c_source_checkpoint,
            start_checkpoint_type="historical_C_source_checkpoint",
            checkpoint_path_override=c_source_checkpoint,
            embedding_path_override=c_source_embedding,
            reproduction_type="reference_eval",
            notes="Additional no-training eval of C source checkpoint.",
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )
        c_source_own_source = str(scan.get("historical_C_source_own_source_checkpoint_resolved_allowed") or "")
        if c_source_own_source and scan.get("historical_C_source_history"):
            u2 = make_stage_training_config(
                scan,
                "C_SOURCE",
                c_source_own_source,
                "historical_C_source_own_source_checkpoint",
                "U2_exact_C_source_from_its_source",
                "train_c_source_reproduction",
                "Historical C source recipe started from its own source checkpoint.",
            )
            u3 = make_stage_training_config(
                scan,
                "C_SOURCE",
                str(START_CHECKPOINT),
                "old_best_checkpoint",
                "U3_C_source_from_old_best_exact_recipe",
                "train_c_source_ablation",
                "Historical C source recipe but started directly from old best.",
            )
            u3.reproduction_type = "c_source_start_checkpoint_ablation"
            groups.update({cfg.group_name: cfg for cfg in (u2, u3)})

    for cfg in groups.values():
        if cfg.train:
            if args.epochs is not None:
                cfg.epochs = int(args.epochs)
            if args.max_batches is not None:
                cfg.max_batches = int(args.max_batches)
            if args.max_mined_pairs is not None:
                cfg.max_mined_pairs = int(args.max_mined_pairs)
        if not cfg.train:
            cfg.seed = int(args.seed)
        if args.batch_size is not None:
            cfg.batch_size = int(args.batch_size)
        if args.num_workers is not None:
            cfg.num_workers = int(args.num_workers)
    return groups


def planned_group_names(scan: dict[str, Any]) -> list[str]:
    names = ["S0_old_best_eval"]
    if scan.get("historical_C_source_checkpoint_resolved_allowed") or scan.get("historical_C_source_embedding"):
        names.append("S1_historical_C_source_eval")
    if scan.get("historical_C_checkpoint") or scan.get("historical_C_embedding"):
        names.append("S2_historical_C_eval")
    if scan.get("historical_D_checkpoint") or scan.get("historical_D_embedding"):
        names.append("S3_historical_D_eval")
    if scan.get("historical_D_continue_checkpoint") or scan.get("historical_D_continue_embedding"):
        names.append("S4_historical_D_continue_eval")
    if scan.get("historical_E1_checkpoint") or scan.get("historical_E1_embedding"):
        names.append("S5_historical_E1_eval")
    if scan.get("historical_E2_checkpoint") or scan.get("historical_E2_embedding"):
        names.append("S6_historical_E2_eval")
    if scan.get("historical_E3_embedding"):
        names.append("S7_historical_E3_eval")
    if not scan.get("historical_C_source_checkpoint_resolved_allowed"):
        return names
    names.extend(
        [
            "T1_exact_C_from_true_source",
            "T2_C_from_old_best_exact_recipe",
            "T3_C_from_true_source_no_softsame",
            "T4_C_from_true_source_no_anchor",
            "T5_C_from_true_source_fixed_gamma6",
            "T6_C_from_true_source_fixed_gamma12",
            "T7_C_from_true_source_no_proto",
            "T8_C_from_true_source_no_hardmine",
        ]
    )
    if not scan.get("historical_C_source_is_old_best"):
        names.append("U1_C_source_eval")
        if scan.get("historical_C_source_history") and scan.get("historical_C_source_own_source_checkpoint_resolved_allowed"):
            names.extend(["U2_exact_C_source_from_its_source", "U3_C_source_from_old_best_exact_recipe"])
    return names


def determine_reproduction_status(row: dict[str, Any], target: dict[str, Any] | None) -> str:
    if not target or target.get("status") != "ok":
        return "failed"
    full_delta = abs(float(row["full1024_eer"]) - float(target["full1024_eer"]))
    stolen_delta = abs(float(row["stolen_key_eer"]) - float(target["stolen_key_eer"]))
    if full_delta <= REPRO_TOLERANCE and stolen_delta <= REPRO_TOLERANCE:
        return "success"
    if full_delta <= 2 * REPRO_TOLERANCE and stolen_delta <= 2 * REPRO_TOLERANCE:
        return "near_success"
    return "failed"


def fill_delta_fields(rows: list[dict[str, Any]]) -> None:
    by_name = {row["group_name"]: row for row in rows if row.get("status") == "ok"}
    refs = {
        "old_best": by_name.get("S0_old_best_eval"),
        "C_source": by_name.get("S1_historical_C_source_eval"),
        "C": by_name.get("S2_historical_C_eval"),
        "D": by_name.get("S3_historical_D_eval"),
        "D_continue": by_name.get("S4_historical_D_continue_eval"),
        "E1": by_name.get("S5_historical_E1_eval"),
        "E2": by_name.get("S6_historical_E2_eval"),
        "E3": by_name.get("S7_historical_E3_eval"),
    }
    for row in rows:
        if row.get("status") != "ok":
            continue
        for label, ref in refs.items():
            if ref:
                row[f"delta_stolen_vs_{label}"] = float(row["stolen_key_eer"]) - float(ref["stolen_key_eer"])
                row[f"delta_full1024_vs_{label}"] = float(row["full1024_eer"]) - float(ref["full1024_eer"])


def row_delta(rows_by_name: dict[str, dict[str, Any]], name: str, ref: str, metric: str) -> float | None:
    row = rows_by_name.get(name)
    ref_row = rows_by_name.get(ref)
    if not row or not ref_row:
        return None
    if row.get("status") != "ok" or ref_row.get("status") != "ok":
        return None
    return float(row[metric]) - float(ref_row[metric])


def component_judgment(delta_full: float | None, delta_stolen: float | None) -> str:
    if delta_full is None and delta_stolen is None:
        return "insufficient_data"
    full_bad = delta_full is not None and delta_full > 0.003
    stolen_bad = delta_stolen is not None and delta_stolen > 0.003
    if full_bad and stolen_bad:
        return "clear_positive_contribution_to_raw_and_weighted_ctm"
    if stolen_bad:
        return "clear_positive_contribution_to_weighted_ctm_stolen"
    if full_bad:
        return "clear_positive_contribution_to_raw_discriminability_only"
    return "no_clear_positive_contribution"


def stage_improvement_judgment(delta_full: float | None, delta_stolen: float | None) -> str:
    if delta_full is None and delta_stolen is None:
        return "insufficient_data"
    full_improves = delta_full is not None and delta_full < -0.003
    stolen_improves = delta_stolen is not None and delta_stolen < -0.003
    full_worse = delta_full is not None and delta_full > 0.003
    stolen_worse = delta_stolen is not None and delta_stolen > 0.003
    if full_improves and stolen_improves:
        return "clear_improvement_in_raw_and_weighted_ctm"
    if stolen_improves:
        return "clear_improvement_in_weighted_ctm_stolen"
    if full_improves:
        return "clear_improvement_in_raw_discriminability_only"
    if full_worse or stolen_worse:
        return "regression"
    return "no_clear_difference"


def build_decision_logic(rows: list[dict[str, Any]], scan: dict[str, Any], t1_status: str | None, u2_status: str | None) -> dict[str, Any]:
    rows_by_name = {row["group_name"]: row for row in rows if row.get("status") == "ok"}
    can_analyze_t = t1_status in {"success", "near_success"}

    def comp(name: str, ref: str, metric: str) -> float | None:
        return row_delta(rows_by_name, name, ref, metric)

    stage_pairs = {
        "old_best_to_C_source": ("S1_historical_C_source_eval", "S0_old_best_eval"),
        "C_source_to_C": ("S2_historical_C_eval", "S1_historical_C_source_eval"),
        "C_to_D": ("S3_historical_D_eval", "S2_historical_C_eval"),
        "D_to_D_continue": ("S4_historical_D_continue_eval", "S3_historical_D_eval"),
        "D_continue_to_E1": ("S5_historical_E1_eval", "S4_historical_D_continue_eval"),
        "E1_to_E2": ("S6_historical_E2_eval", "S5_historical_E1_eval"),
        "E2_to_E3": ("S7_historical_E3_eval", "S6_historical_E2_eval"),
    }
    stage_contribution = {
        label: {
            "comparison": f"{name} - {ref}",
            "delta_full1024": comp(name, ref, "full1024_eer"),
            "delta_stolen": comp(name, ref, "stolen_key_eer"),
        }
        for label, (name, ref) in stage_pairs.items()
    }
    available_stage_deltas = {
        label: detail["delta_stolen"]
        for label, detail in stage_contribution.items()
        if detail["delta_stolen"] is not None
    }
    largest_improvement_stage = min(available_stage_deltas, key=available_stage_deltas.get) if available_stage_deltas else "inconclusive"

    decision = {
        "threshold_for_meaningful_eer_delta": 0.003,
        "reproduction_success_rule": {
            "target": "historical reference row for the same stage",
            "tolerance_each_metric": REPRO_TOLERANCE,
        },
        "c_stage_chain_contribution": stage_contribution,
        "largest_improvement_stage": largest_improvement_stage,
        "C_stage_contribution": {
            "comparison": "S2_historical_C_eval - S0_old_best_eval",
            "delta_full1024": comp("S2_historical_C_eval", "S0_old_best_eval", "full1024_eer"),
            "delta_stolen": comp("S2_historical_C_eval", "S0_old_best_eval", "stolen_key_eer"),
        },
        "C_source_contribution": {
            "comparison": "S1_historical_C_source_eval - S0_old_best_eval",
            "delta_full1024": comp("S1_historical_C_source_eval", "S0_old_best_eval", "full1024_eer"),
            "delta_stolen": comp("S1_historical_C_source_eval", "S0_old_best_eval", "stolen_key_eer"),
        },
        "C_recipe_reproducibility": {
            "comparison": "T1_exact_C_from_true_source - S2_historical_C_eval",
            "delta_full1024": comp("T1_exact_C_from_true_source", "S2_historical_C_eval", "full1024_eer"),
            "delta_stolen": comp("T1_exact_C_from_true_source", "S2_historical_C_eval", "stolen_key_eer"),
            "status": t1_status or "not_run",
        },
        "C_old_best_start_contribution": {
            "comparison": "T2_C_from_old_best_exact_recipe - T1_exact_C_from_true_source",
            "delta_full1024": comp("T2_C_from_old_best_exact_recipe", "T1_exact_C_from_true_source", "full1024_eer"),
            "delta_stolen": comp("T2_C_from_old_best_exact_recipe", "T1_exact_C_from_true_source", "stolen_key_eer"),
        },
        "C_ablation_enabled": can_analyze_t,
        "C_ablation_rule": "T3-T8 are interpreted only when T1 reproduction_status is success or near_success.",
        "C_component_contribution": {
            name: {
                "comparison": f"{name} - T1_exact_C_from_true_source",
                "delta_full1024": comp(name, "T1_exact_C_from_true_source", "full1024_eer") if can_analyze_t else None,
                "delta_stolen": comp(name, "T1_exact_C_from_true_source", "stolen_key_eer") if can_analyze_t else None,
            }
            for name in [
                "T3_C_from_true_source_no_softsame",
                "T4_C_from_true_source_no_anchor",
                "T5_C_from_true_source_fixed_gamma6",
                "T6_C_from_true_source_fixed_gamma12",
                "T7_C_from_true_source_no_proto",
                "T8_C_from_true_source_no_hardmine",
            ]
        },
        "C_source_reproducibility": {
            "U2_status": u2_status or "not_run",
            "U2_vs_C_source": {
                "comparison": "U2_exact_C_source_from_its_source - S1_historical_C_source_eval",
                "delta_full1024": comp("U2_exact_C_source_from_its_source", "S1_historical_C_source_eval", "full1024_eer"),
                "delta_stolen": comp("U2_exact_C_source_from_its_source", "S1_historical_C_source_eval", "stolen_key_eer"),
            },
            "U3_old_best_direct_vs_U2": {
                "comparison": "U3_C_source_from_old_best_exact_recipe - U2_exact_C_source_from_its_source",
                "delta_full1024": comp("U3_C_source_from_old_best_exact_recipe", "U2_exact_C_source_from_its_source", "full1024_eer"),
                "delta_stolen": comp("U3_C_source_from_old_best_exact_recipe", "U2_exact_C_source_from_its_source", "stolen_key_eer"),
            },
        },
        "mismatch_diagnosis_if_failed": []
        if can_analyze_t
        else [
            "T1 did not reproduce historical C within tolerance.",
            "C source checkpoint may be wrong.",
            "C config may be incomplete.",
            "Seed or data order may differ.",
            "Evaluator protocol may differ.",
            "Loss history should be compared against historical C.",
            "There may be a hidden source or earlier continuation.",
            "Optimizer or scheduler state may be missing.",
        ],
        "historical_C_true_source_checkpoint": scan.get("historical_C_source_checkpoint_resolved_allowed"),
        "historical_C_source_is_old_best": bool(scan.get("historical_C_source_is_old_best")),
        "historical_C_uses_proto": bool(scan.get("C_uses_proto")),
        "historical_C_uses_protocol_hardmine": bool(scan.get("C_uses_protocol_hardmine")),
        "historical_E3_embedding_found": bool(scan.get("historical_E3_embedding")),
    }
    for detail in decision["c_stage_chain_contribution"].values():
        delta = detail["delta_stolen"]
        if delta is None:
            detail["judgment"] = "insufficient_data"
        elif delta <= -0.003:
            detail["judgment"] = "comparison_row_is_better"
        elif delta >= 0.003:
            detail["judgment"] = "comparison_row_is_worse"
        else:
            detail["judgment"] = "no_clear_difference"
    for key in ("C_stage_contribution", "C_source_contribution"):
        decision[key]["judgment"] = stage_improvement_judgment(decision[key]["delta_full1024"], decision[key]["delta_stolen"])
    for key in ("C_recipe_reproducibility", "C_old_best_start_contribution"):
        decision[key]["judgment"] = component_judgment(decision[key]["delta_full1024"], decision[key]["delta_stolen"])
    for detail in decision["C_component_contribution"].values():
        detail["judgment"] = component_judgment(detail["delta_full1024"], detail["delta_stolen"])
    for detail in decision["C_source_reproducibility"].values():
        if isinstance(detail, dict) and "delta_stolen" in detail:
            detail["judgment"] = component_judgment(detail["delta_full1024"], detail["delta_stolen"])
    return decision


def metric_pair(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "full1024_eer": row.get("full1024_eer"),
        "stolen_key_eer": row.get("stolen_key_eer"),
        "ctm_weighted_eer": row.get("ctm_weighted_eer"),
        "unknown_key_eer": row.get("unknown_key_eer"),
        "status": row.get("status"),
    }


def build_key_findings(rows: list[dict[str, Any]], scan: dict[str, Any], t1_status: str | None, t2_status: str | None, u2_status: str | None, u3_status: str | None, decision_logic: dict[str, Any]) -> dict[str, Any]:
    rows_by_name = {row["group_name"]: row for row in rows}
    components = decision_logic["C_component_contribution"]
    likely = decision_logic.get("largest_improvement_stage") or "inconclusive"
    c_source_repro = decision_logic.get("C_source_reproducibility", {})

    return {
        "1_historical_C_true_source_checkpoint": scan.get("historical_C_source_checkpoint_resolved_allowed"),
        "2_C_starts_from_old_best": bool(scan.get("historical_C_source_is_old_best")),
        "3_old_best_C_source_C_D_Dcontinue_E1_E2_E3_metrics": {
            "old_best": metric_pair(rows_by_name.get("S0_old_best_eval")),
            "C_source": metric_pair(rows_by_name.get("S1_historical_C_source_eval")),
            "C": metric_pair(rows_by_name.get("S2_historical_C_eval")),
            "D": metric_pair(rows_by_name.get("S3_historical_D_eval")),
            "D_continue": metric_pair(rows_by_name.get("S4_historical_D_continue_eval")),
            "E1": metric_pair(rows_by_name.get("S5_historical_E1_eval")),
            "E2": metric_pair(rows_by_name.get("S6_historical_E2_eval")),
            "E3": metric_pair(rows_by_name.get("S7_historical_E3_eval")),
        },
        "4_largest_improvement_still_old_best_to_C": likely in {"old_best_to_C", "old_best_to_C_source"},
        "5_T1_reproduced_C": {
            "status": t1_status or "not_run",
            "metrics": metric_pair(rows_by_name.get("T1_exact_C_from_true_source")),
            "target": metric_pair(rows_by_name.get("S2_historical_C_eval")),
        },
        "6_T2_old_best_C_recipe_reproduced": {
            "status": t2_status or "not_run",
            "metrics": metric_pair(rows_by_name.get("T2_C_from_old_best_exact_recipe")),
            "target": metric_pair(rows_by_name.get("S2_historical_C_eval")),
            "success": t2_status in {"success", "near_success"},
        },
        "7_C_softsame_key": components.get("T3_C_from_true_source_no_softsame"),
        "8_C_anchor_key": components.get("T4_C_from_true_source_no_anchor"),
        "9_C_gamma_anneal_key": {
            "fixed_gamma6": components.get("T5_C_from_true_source_fixed_gamma6"),
            "fixed_gamma12": components.get("T6_C_from_true_source_fixed_gamma12"),
        },
        "10_C_proto_and_hardmine_exist": {
            "proto": bool(scan.get("C_uses_proto")),
            "hardmine": bool(scan.get("C_uses_protocol_hardmine")),
            "proto_ablation": components.get("T7_C_from_true_source_no_proto"),
            "hardmine_ablation": components.get("T8_C_from_true_source_no_hardmine"),
        },
        "11_C_source_already_close_to_C": {
            "C_source_to_C": decision_logic.get("c_stage_chain_contribution", {}).get("C_source_to_C"),
        },
        "12_need_to_trace_before_C": bool(
            not scan.get("historical_C_source_is_old_best")
            and t2_status == "failed"
        ),
        "13_most_likely_gain_source": likely,
        "extra_C_source_reproduction": {
            "U2_status": u2_status or "not_run",
            "U3_status": u3_status or "not_run",
            "U2": metric_pair(rows_by_name.get("U2_exact_C_source_from_its_source")),
            "U3": metric_pair(rows_by_name.get("U3_C_source_from_old_best_exact_recipe")),
            "details": c_source_repro,
        },
        "14_still_supports_dropping_KC_NCT_as_main_scheme": True,
        "15_current_main_scheme_raw_embedding_plus_new_CTM_weighted": True,
    }


def print_core_metrics(rows: list[dict[str, Any]]) -> None:
    by_name = {row["group_name"]: row for row in rows}
    for name in [
        "S0_old_best_eval",
        "S1_historical_C_source_eval",
        "S2_historical_C_eval",
        "S3_historical_D_eval",
        "S4_historical_D_continue_eval",
        "S5_historical_E1_eval",
        "S6_historical_E2_eval",
        "S7_historical_E3_eval",
        "T1_exact_C_from_true_source",
        "T2_C_from_old_best_exact_recipe",
        "U2_exact_C_source_from_its_source",
        "U3_C_source_from_old_best_exact_recipe",
    ]:
        row = by_name.get(name)
        if not row:
            print(f"{name}: not run", flush=True)
        elif row.get("status") != "ok":
            print(f"{name}: failed ({row.get('notes')})", flush=True)
        else:
            print(
                f"{name}: full1024={float(row['full1024_eer']):.6f} "
                f"ctm_w/stolen={float(row['stolen_key_eer']):.6f} "
                f"ctm_un={float(row['ctm_unweighted_eer']):.6f} "
                f"unknown={float(row['unknown_key_eer']):.6f}",
                flush=True,
            )


def list_new_files() -> list[str]:
    return [str(path) for path in sorted(EXPERIMENT_ROOT.rglob("*")) if path.is_file()]


SUMMARY_FIELDS = [
    "group_name",
    "group_type",
    "seed",
    "start_checkpoint",
    "start_checkpoint_type",
    "config_path",
    "checkpoint_path",
    "embedding_path",
    "reproduction_type",
    "reproduction_status",
    "status",
    "notes",
    "use_softsame",
    "lambda_softsame",
    "use_proto",
    "lambda_proto",
    "use_anchor",
    "lambda_anchor",
    "use_protocol_hardmine",
    "lambda_protocol_hardmine",
    "lambda_protocol_pair_anchor",
    "hardmine_mode",
    "gamma_start",
    "gamma_end",
    "gamma_schedule",
    "lr",
    "epochs",
    "max_train_samples",
    "batch_size",
    "protocol_batch_size",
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
    "loss_protocol_hardmine_final",
    "loss_protocol_pair_anchor_final",
    "loss_bit_balance_final",
    "loss_binary_same_final",
    "gamma_final",
    "delta_stolen_vs_old_best",
    "delta_stolen_vs_C_source",
    "delta_stolen_vs_C",
    "delta_stolen_vs_D",
    "delta_stolen_vs_D_continue",
    "delta_stolen_vs_E1",
    "delta_stolen_vs_E2",
    "delta_stolen_vs_E3",
    "delta_full1024_vs_old_best",
    "delta_full1024_vs_C_source",
    "delta_full1024_vs_C",
    "delta_full1024_vs_D",
    "delta_full1024_vs_D_continue",
    "delta_full1024_vs_E1",
    "delta_full1024_vs_E2",
    "delta_full1024_vs_E3",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="C-stage raw embedding continuation attribution.")
    parser.add_argument("--device", type=str, default="", help="cuda, cpu, or empty for auto")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-mined-pairs", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def run_one_group(cfg: GroupConfig, device: torch.device, args: argparse.Namespace) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    artifacts: dict[str, Any] = {"configs": [str(cfg.config_path())], "checkpoints": [], "embeddings": []}
    write_config(cfg)
    history: list[dict[str, Any]] = []
    if cfg.train and not args.skip_train:
        history = train_group(cfg, device=device, force=bool(args.force))
        artifacts["checkpoints"].append(str(cfg.checkpoint_path()))
    elif cfg.train and cfg.history_json_path().exists():
        with open(cfg.history_json_path(), "r", encoding="utf-8") as handle:
            history = json.load(handle).get("history", [])

    if not cfg.embedding_path().exists():
        if cfg.train or cfg.group_name in {"S0_old_best_eval", "S1_historical_C_source_eval"} or (cfg.checkpoint_path_override and not cfg.embedding_path_override):
            export_summary = export_test_embeddings(
                checkpoint_path=cfg.checkpoint_path(),
                output_path=cfg.embedding_path(),
                batch_size=int(cfg.batch_size),
                num_workers=int(cfg.num_workers),
                force=bool(args.force),
            )
            artifacts["embeddings"].append(export_summary)
    elif cfg.embedding_path().resolve().is_relative_to(EXPERIMENT_ROOT.resolve()):
        artifacts["embeddings"].append({"path": str(cfg.embedding_path()), "status": "exists"})

    if args.skip_eval:
        return None, artifacts
    row = evaluate_group(cfg, history)
    return row, artifacts


def main() -> None:
    print(
        "C-STAGE ATTRIBUTION MODE: all outputs will be written only under "
        "/root/autodl-tmp/cui/bio/WhyImprove/CStageAttribution",
        flush=True,
    )
    args = parse_args()
    ensure_dirs()
    scan = scan_c_stage_recipe(write=True)
    groups = build_group_configs(scan, args)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {"configs": [], "checkpoints": [], "embeddings": [], "reports": [str(SCAN_JSON)]}

    group_names = planned_group_names(scan)
    t1_status: str | None = None
    t2_status: str | None = None
    u2_status: str | None = None
    u3_status: str | None = None

    for name in group_names:
        if name not in groups:
            print(f"\n=== {name} skipped: config unavailable ===", flush=True)
            rows.append(skipped_group_row(name, "skipped", "Group skipped because required config/component was unavailable."))
            continue
        cfg = groups[name]
        print(f"\n=== {name} ===", flush=True)
        try:
            row, group_artifacts = run_one_group(cfg, device, args)
            for key, value in group_artifacts.items():
                artifacts.setdefault(key, []).extend(value)
            if row is not None:
                by_name = {r["group_name"]: r for r in rows if r.get("status") == "ok"}
                if name == "T1_exact_C_from_true_source":
                    t1_status = determine_reproduction_status(row, by_name.get("S2_historical_C_eval"))
                    row["reproduction_status"] = t1_status
                    groups[name].reproduction_status = t1_status
                if name == "T2_C_from_old_best_exact_recipe":
                    t2_status = determine_reproduction_status(row, by_name.get("S2_historical_C_eval"))
                    row["reproduction_status"] = t2_status
                    groups[name].reproduction_status = t2_status
                if name == "U2_exact_C_source_from_its_source":
                    u2_status = determine_reproduction_status(row, by_name.get("S1_historical_C_source_eval"))
                    row["reproduction_status"] = u2_status
                    groups[name].reproduction_status = u2_status
                if name == "U3_C_source_from_old_best_exact_recipe":
                    u3_status = determine_reproduction_status(row, by_name.get("S1_historical_C_source_eval"))
                    row["reproduction_status"] = u3_status
                    groups[name].reproduction_status = u3_status
                rows.append(row)
                print(
                    f"{name}: full1024={float(row['full1024_eer']):.6f} "
                    f"weighted/stolen={float(row['stolen_key_eer']):.6f} "
                    f"unweighted={float(row['ctm_unweighted_eer']):.6f}",
                    flush=True,
                )
        except Exception as exc:
            row = failed_group_row(cfg, exc)
            rows.append(row)
            if name == "T1_exact_C_from_true_source":
                t1_status = "failed"
            if name == "T2_C_from_old_best_exact_recipe":
                t2_status = "failed"
            if name == "U2_exact_C_source_from_its_source":
                u2_status = "failed"
            if name == "U3_C_source_from_old_best_exact_recipe":
                u3_status = "failed"
            print(f"{name} failed: {type(exc).__name__}: {exc}", flush=True)

    fill_delta_fields(rows)
    decision_logic = build_decision_logic(rows, scan, t1_status, u2_status)
    key_findings = build_key_findings(rows, scan, t1_status, t2_status, u2_status, u3_status, decision_logic)

    output = {
        "config": {
            "experiment_root": str(EXPERIMENT_ROOT),
            "writes_only_under": str(EXPERIMENT_ROOT),
            "no_kcnct_training": True,
            "G": G_BITS,
            "confidence_power": CONFIDENCE_POWER,
            "num_ctm_seeds": NUM_CTM_SEEDS,
            "seed_prefix": SEED_PREFIX,
            "selector_mode": CTM_SELECTOR_MODE,
            "protocol": {
                "enrollment": "minimum impression_id per user/finger",
                "genuine": "remaining impressions of same user/finger",
                "impostor_or_stolen": "other-user probes with target key",
                "unknown_key": "other-user probes with wrong/unknown key",
            },
        },
        "references": {
            "REF_old_best_raw": {
                "checkpoint": str(START_CHECKPOINT),
                "known_full1024_eer_range": [0.084893, 0.085057],
                "known_new_CTM_weighted_stolen_key_eer_range": [0.082545, 0.087389],
            },
            "REF_current_raw_embedding": {
                "embedding": str(E3_REFERENCE_EMBEDDING),
                "target_full1024_eer": 0.076355,
                "target_new_CTM_unweighted_stolen_key_eer": 0.080000,
                "target_new_CTM_weighted_stolen_key_eer": 0.078670,
                "target_unknown_key_eer": 0.000131,
            },
            "KC_NCT_effect_retest_note": (
                "Raw identity remains better than KC-NCT; this experiment does not train KC-NCT and treats "
                "current_raw_embedding + new_CTM_weighted as the main scheme unless contradicted."
            ),
        },
        "c_stage_recipe_scan": scan,
        "rows": rows,
        "decision_logic": decision_logic,
        "key_findings": key_findings,
        "artifacts": artifacts,
        "new_files": list_new_files(),
    }
    write_csv(rows, SUMMARY_CSV, fieldnames=SUMMARY_FIELDS)
    save_json(output, SUMMARY_JSON)

    t_components = decision_logic.get("C_component_contribution", {})
    t_ranked = sorted(
        [
            (name, detail)
            for name, detail in t_components.items()
            if detail.get("delta_full1024") is not None or detail.get("delta_stolen") is not None
        ],
        key=lambda item: max(float(item[1].get("delta_stolen") or 0.0), float(item[1].get("delta_full1024") or 0.0)),
        reverse=True,
    )
    biggest = t_ranked[0] if t_ranked else None
    biggest_delta = max(float(biggest[1].get("delta_stolen") or 0.0), float(biggest[1].get("delta_full1024") or 0.0)) if biggest else 0.0
    next_multiseed = bool(t1_status in {"success", "near_success"} and biggest_delta > 0.003)
    continue_before_c = bool((not scan.get("historical_C_source_is_old_best")) and t2_status == "failed")

    print("\nC-STAGE ATTRIBUTION SUMMARY", flush=True)
    print("1. New files:", flush=True)
    for path in list_new_files():
        print(f"   {path}", flush=True)
    print(f"2. C true source checkpoint: {scan.get('historical_C_source_checkpoint_resolved_allowed')}", flush=True)
    print(f"   C source name: {scan.get('historical_C_source_name')}", flush=True)
    print(f"   C source is old best: {scan.get('historical_C_source_is_old_best')}", flush=True)
    print("3. old best / C source / C / D / D continue / E1 / E2 / E3 core metrics:", flush=True)
    print_core_metrics(rows)
    print(f"4. T1 reproduction: {t1_status or 'not_run'}; T2 old-best C recipe: {t2_status or 'not_run'}; U2 C-source reproduction: {u2_status or 'not_run'}; U3 old-best C-source recipe: {u3_status or 'not_run'}", flush=True)
    print("5. T3-T8 ablation ranking:", flush=True)
    if t_ranked:
        for name, detail in t_ranked:
            print(
                f"   {name}: delta_stolen_vs_T1={float(detail.get('delta_stolen') or 0.0):.6f}, "
                f"delta_full_vs_T1={float(detail.get('delta_full1024') or 0.0):.6f}, "
                f"judgment={detail.get('judgment')}",
                flush=True,
            )
    else:
        print("   not analyzable", flush=True)
    print(f"6. largest degradation: {biggest[0] if biggest else 'none'}", flush=True)
    print(f"7. largest improvement stage: {key_findings['13_most_likely_gain_source']}", flush=True)
    print(f"8. need to trace before C: {continue_before_c}", flush=True)
    print(f"9. One-line conclusion: {key_findings['13_most_likely_gain_source']}", flush=True)
    print(f"recommend multi-seed stability next: {next_multiseed}", flush=True)
    print(f"csv : {SUMMARY_CSV}", flush=True)
    print(f"json: {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
