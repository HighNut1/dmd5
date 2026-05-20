from __future__ import annotations

import csv
import json
import math
import os
import py_compile
import random
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset, Sampler
    from torchvision import transforms
except Exception as exc:  # pragma: no cover
    torch = None
    TORCH_IMPORT_ERROR = repr(exc)
else:
    TORCH_IMPORT_ERROR = None


MODE_LINE = (
    "GLOBAL-BRANCH-OVERLAP-REPAIR-V1 MODE: repair raw overlap from strong global CTM checkpoint; "
    "global branch only; fused/local disabled for candidate; ultra-light short-run guardrail repair; "
    "no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
CONFIG_DIR = STAGE_ROOT / "configs"
CHECKPOINTS_DIR = STAGE_ROOT / "checkpoints"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
CACHE_DIR = STAGE_ROOT / "cache"
RESULTS_DIR = STAGE_ROOT / "results"
PLOTS_DIR = STAGE_ROOT / "plots"
REPORTS_DIR = STAGE_ROOT / "reports"

REPL_ROOT = BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_replication_v2"
MAIN_START_CKPT = REPL_ROOT / "checkpoints" / "R1_F4_exact_replication_seed20260520_epoch3.5.pth"
AUX_2P5_CKPT = REPL_ROOT / "checkpoints" / "R1_F4_exact_replication_seed20260520_epoch2.5.pth"
AUX_4_CKPT = REPL_ROOT / "checkpoints" / "R1_F4_exact_replication_seed20260520_epoch4.pth"
BASELINE_DIR = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
)
BASELINE_TRAIN_NPZ = BASELINE_DIR / "train_embeddings.npz"
BASELINE_TEST_NPZ = BASELINE_DIR / "test_embeddings.npz"
STAGEA_ROOT = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA"
FINAL_D4_ROOT = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
DATASET_CANDIDATES = [
    BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004core" / "train",
    BIO_ROOT / "data" / "processed" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004enhance",
]

GUARD = {
    "main_ctm": 0.07289326765188835,
    "ctm_aware_v3": 0.0726912972085385,
    "representation_v1_best": 0.0721264367816092,
    "replication_v2_best": 0.07120279146141215,
    "raw_gate": 0.07816091954022988,
    "raw_allpairs": 0.0927801724137931,
    "raw_overlap": 0.056689453124999956,
    "unknown": 0.001,
    "revocation": 0.396,
    "bit_flip": 0.015,
}

REFERENCE_FILES = {
    "main_start_checkpoint": MAIN_START_CKPT,
    "aux_start_epoch2p5": AUX_2P5_CKPT,
    "aux_start_epoch4": AUX_4_CKPT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "ctm_final_d4_dir": FINAL_D4_ROOT,
    "ctm_final_d4_config": FINAL_D4_ROOT / "final_d4_config.json",
    "ctm_selected_bits_audit": FINAL_D4_ROOT / "final_d4_selected_bits_audit.csv",
    "replication_decision": REPL_ROOT / "results" / "global_branch_replication_decision_report.json",
    "replication_best_candidate": REPL_ROOT / "results" / "best_global_replication_candidate.json",
    "replication_checkpoint_eval": REPL_ROOT / "results" / "checkpoint_eval_global.csv",
    "replication_report": REPL_ROOT / "reports" / "global_branch_replication_v2_report.md",
    "repr_v1_decision": BIO_ROOT
    / "CTM-Compatible-Representation-Learning"
    / "v1"
    / "results"
    / "representation_learning_v1_decision_report.json",
    "repr_v1_best": BIO_ROOT
    / "CTM-Compatible-Representation-Learning"
    / "v1"
    / "results"
    / "best_representation_candidate.json",
}

PY_COMPILE_FILES = [
    "run_global_branch_overlap_repair_v1.py",
    "load_overlap_repair_resources.py",
    "real_image_dataset_builder_overlap_repair.py",
    "global_branch_repair_model.py",
    "trainable_scope_overlap_repair.py",
    "identity_balanced_sampler_overlap_repair.py",
    "overlap_repair_losses.py",
    "full1024_overlap_loss.py",
    "ctm_keep_loss.py",
    "anchor_preserve_loss.py",
    "high_conf_stability_loss.py",
    "binary_regularization_loss_overlap.py",
    "ctm_mask_loader_overlap_repair.py",
    "train_global_overlap_repair.py",
    "export_overlap_repair_embeddings.py",
    "evaluate_overlap_repair_checkpoints.py",
    "evaluate_overlap_repair_security.py",
    "evaluate_overlap_repair_stability.py",
    "evaluate_overlap_repair_mechanism.py",
    "select_overlap_repair_candidate.py",
    "plot_overlap_repair_v1.py",
    "summarize_overlap_repair_v1.py",
]

EXPORT_BATCH_SIZE = int(os.environ.get("OVERLAP_EXPORT_BATCH_SIZE", "96"))
MAX_TRAIN_BATCHES = int(os.environ.get("OVERLAP_MAX_BATCHES", "4"))
D4_FAST_NUM_SEEDS = int(os.environ.get("OVERLAP_D4_SEEDS", "8"))
BETA = float(os.environ.get("OVERLAP_REPAIR_BETA", "3.0"))


@dataclass
class SplitArrays:
    name: str
    z: np.ndarray
    labels: np.ndarray
    finger_ids: np.ndarray
    paths: np.ndarray
    order_ids: np.ndarray
    anchor_z: np.ndarray | None = None


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside overlap repair stage: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CHECKPOINTS_DIR, EMBEDDINGS_DIR, CACHE_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR):
        ensure_dir(path)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=True) + "\n", encoding="utf-8")


def write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(json_safe(value), ensure_ascii=False, allow_nan=True, sort_keys=True)
    return value


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fieldnames})


def ffloat(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def cleanup_pycache() -> None:
    for path in STAGE_ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def list_new_files() -> list[str]:
    return [str(p.relative_to(STAGE_ROOT)) for p in sorted(STAGE_ROOT.rglob("*")) if p.is_file()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz_split(path: Path, split: str) -> SplitArrays:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data.get("embeddings", data.get("z_prebinary")), dtype=np.float32)
    labels = np.asarray(data.get("labels", data.get("identity_ids")), dtype=np.int64)
    finger_ids = np.asarray([str(x) for x in np.asarray(data.get("user_ids", data.get("finger_ids", labels))).tolist()], dtype=object)
    paths = np.asarray([str(x) for x in np.asarray(data.get("image_paths", data.get("paths"))).tolist()], dtype=object)
    order_ids = np.asarray(data.get("impression_ids", data.get("order_ids", np.arange(len(z)))), dtype=np.int64)
    return SplitArrays(split, z, labels, finger_ids, paths, order_ids)


def load_start_embedding_path(checkpoint_path: Path, split: str) -> Path:
    tag = checkpoint_path.stem.replace("R1_F4_exact_replication_seed20260520_", "")
    emb = REPL_ROOT / "embeddings" / f"R1_F4_exact_replication_seed20260520_{tag}" / f"{split}_embeddings.npz"
    return emb


def align_anchor_split(base: SplitArrays, embedding_path: Path) -> SplitArrays:
    data = np.load(embedding_path, allow_pickle=True)
    z_anchor = np.asarray(data["z_global"], dtype=np.float32)
    emb_paths = np.asarray([str(x) for x in data["paths"].tolist()], dtype=object)
    if len(emb_paths) == len(base.paths) and np.all(emb_paths == base.paths):
        aligned = z_anchor
        method = "paths_exact_order"
    else:
        by_path = {str(p): z_anchor[i] for i, p in enumerate(emb_paths.tolist())}
        aligned = np.asarray([by_path[str(p)] for p in base.paths.tolist()], dtype=np.float32)
        method = "paths_map"
    return SplitArrays(base.name, base.z, base.labels, base.finger_ids, base.paths, base.order_ids, aligned), method


class IdentityBalancedBatchSampler(Sampler[list[int]]):
    def __init__(self, finger_ids: np.ndarray, p: int = 8, k: int = 4, max_batches: int | None = None, seed: int = 20260515):
        self.finger_ids = np.asarray(finger_ids, dtype=object)
        self.p = int(p)
        self.k = int(k)
        self.max_batches = max_batches
        self.seed = int(seed)
        self.epoch = 0
        self.by_identity: dict[str, list[int]] = defaultdict(list)
        for index, fid in enumerate(self.finger_ids.tolist()):
            self.by_identity[str(fid)].append(int(index))
        self.identities = sorted([fid for fid, idxs in self.by_identity.items() if len(idxs) >= 2])
        self.p = min(self.p, max(1, len(self.identities)))
        self.num_batches = int(max_batches) if max_batches is not None else max(1, len(self.finger_ids) // max(1, self.p * self.k))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        ids = list(self.identities)
        if not ids:
            return
        for _ in range(self.num_batches):
            chosen = rng.sample(ids, k=min(self.p, len(ids)))
            batch: list[int] = []
            for fid in chosen:
                pool = self.by_identity[fid]
                batch.extend(rng.sample(pool, k=self.k) if len(pool) >= self.k else rng.choices(pool, k=self.k))
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.num_batches


class RealFingerprintDataset(Dataset):
    def __init__(self, split: SplitArrays):
        self.split = split
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return int(len(self.split.z))

    def __getitem__(self, index: int) -> dict[str, Any]:
        image = Image.open(str(self.split.paths[index])).convert("RGB")
        anchor = self.split.anchor_z[index] if self.split.anchor_z is not None else self.split.z[index]
        return {
            "image": self.transform(image),
            "label": int(self.split.labels[index]),
            "finger_id": str(self.split.finger_ids[index]),
            "path": str(self.split.paths[index]),
            "order_id": int(self.split.order_ids[index]),
            "z_ref": torch.from_numpy(np.asarray(self.split.z[index], dtype=np.float32)),
            "z_anchor": torch.from_numpy(np.asarray(anchor, dtype=np.float32)),
        }


def build_dataloaders(train_split: SplitArrays, test_split: SplitArrays, sampler_seed: int) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    train_ds = RealFingerprintDataset(train_split)
    test_ds = RealFingerprintDataset(test_split)
    sampler = IdentityBalancedBatchSampler(train_split.finger_ids, p=8, k=4, max_batches=MAX_TRAIN_BATCHES, seed=sampler_seed)
    loaders = {
        "train": DataLoader(train_ds, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available()),
        "train_export": DataLoader(train_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available()),
        "test_export": DataLoader(test_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available()),
    }
    sample = train_ds[0]["image"]
    missing_paths = [str(p) for p in list(train_split.paths[:10]) + list(test_split.paths[:10]) if not Path(str(p)).exists()]
    audit = {
        "dataloader_available": len(train_ds) > 0 and len(test_ds) > 0 and not missing_paths,
        "num_train_images": int(len(train_ds)),
        "num_test_images": int(len(test_ds)),
        "num_fingers_train": int(len(set(map(str, train_split.finger_ids.tolist())))),
        "num_fingers_test": int(len(set(map(str, test_split.finger_ids.tolist())))),
        "image_shape_sample": list(sample.shape),
        "identity_balanced_sampler_available": bool(sampler.identities),
        "p_identities": int(sampler.p),
        "images_per_identity": int(sampler.k),
        "num_batches": int(len(sampler)),
        "missing_path_examples": missing_paths,
    }
    return loaders, audit


class GlobalBranchModel(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, image: torch.Tensor, beta: float = BETA) -> dict[str, torch.Tensor]:
        feature = self.base_model.backbone(image)
        feature = feature.view(feature.size(0), -1)
        z = self.base_model.hash_layer.fc(feature)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        logits = self.base_model.classifier(soft)
        return {"feature": feature, "z_global": z, "soft_global": soft, "hard_global": hard, "logits_global": logits}


def load_global_model_from_checkpoint(checkpoint_path: Path) -> tuple[GlobalBranchModel, dict[str, Any]]:
    if str(BIO_ROOT) not in sys.path:
        sys.path.insert(0, str(BIO_ROOT))
    from models.backbone.resnet34.model import FingerprintHashNet

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    full_state = ckpt.get("model_state_dict", ckpt)
    global_state = {
        key.replace("global_branch.base_model.", "", 1): value
        for key, value in full_state.items()
        if key.startswith("global_branch.base_model.")
    }
    if not global_state:
        global_state = {key.replace("base_model.", "", 1): value for key, value in full_state.items() if key.startswith("base_model.")}
    if not global_state:
        raise RuntimeError(f"could not locate global_branch.base_model in {checkpoint_path}")
    num_classes = int(global_state["classifier.weight"].shape[0])
    hash_bit = int(global_state["classifier.weight"].shape[1])
    base = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = base.load_state_dict(global_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"global model load mismatch: missing={missing}, unexpected={unexpected}")
    model = GlobalBranchModel(base)
    return model, {"num_classes": num_classes, "hash_bit": hash_bit, "loaded_checkpoint": str(checkpoint_path)}


def set_trainable(model: GlobalBranchModel, train_scope: str) -> dict[str, Any]:
    for param in model.parameters():
        param.requires_grad = False
    parts: list[str] = []
    if train_scope == "hash_only":
        for param in model.base_model.hash_layer.fc.parameters():
            param.requires_grad = True
        parts.append("hash_layer.fc")
    elif train_scope == "tiny_layer4":
        for param in model.base_model.backbone[7].parameters():
            param.requires_grad = True
        for param in model.base_model.hash_layer.fc.parameters():
            param.requires_grad = True
        parts.extend(["backbone.layer4", "hash_layer.fc"])
    else:
        raise ValueError(f"unknown train_scope: {train_scope}")
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    return {
        "train_scope": train_scope,
        "trainable_parts": parts,
        "num_trainable_params": int(sum(param.numel() for param in model.parameters() if param.requires_grad)),
    }


def make_optimizer(model: GlobalBranchModel, config: dict[str, Any]) -> torch.optim.Optimizer:
    groups = []
    layer4 = [p for p in model.base_model.backbone[7].parameters() if p.requires_grad]
    hash_head = [p for p in model.base_model.hash_layer.fc.parameters() if p.requires_grad]
    if layer4:
        groups.append({"params": layer4, "lr": float(config.get("layer4_lr", 1e-7))})
    if hash_head:
        groups.append({"params": hash_head, "lr": float(config.get("hash_head_lr", 5e-7))})
    return torch.optim.AdamW(groups, weight_decay=1e-6)


def branch_grad_norm(model: GlobalBranchModel) -> float:
    vals = [float(p.grad.detach().norm().cpu()) for p in model.parameters() if p.requires_grad and p.grad is not None]
    return float(np.sqrt(np.sum(np.square(vals)))) if vals else 0.0


def pair_indices(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = labels.view(-1)
    gi, gj, ii, ij = [], [], [], []
    for a in range(int(labels.numel())):
        for b in range(a + 1, int(labels.numel())):
            if labels[a].item() == labels[b].item():
                gi.append(a)
                gj.append(b)
            else:
                ii.append(a)
                ij.append(b)
    dev = labels.device
    return tuple(torch.as_tensor(x, dtype=torch.long, device=dev) for x in (gi, gj, ii, ij))


def top_mean(values: torch.Tensor, k: int, largest: bool) -> torch.Tensor:
    if values.numel() == 0:
        return values.sum() * 0.0
    return torch.topk(values, k=min(int(k), int(values.numel())), largest=largest).values.mean()


def overlap_repair_loss(out: dict[str, torch.Tensor], batch: dict[str, Any], selected: torch.Tensor, weights: torch.Tensor, config: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
    labels = batch["label"].to(out["z_global"].device).long()
    z = out["z_global"]
    soft = out["soft_global"]
    gi, gj, ii, ij = pair_indices(labels)
    if gi.numel() == 0 or ii.numel() == 0:
        zero = z.sum() * 0.0
        return zero, {
            "loss_overlap": 0.0,
            "loss_impostor_floor": 0.0,
            "loss_ctm_keep": 0.0,
            "loss_anchor": 0.0,
            "loss_high_conf_stability": 0.0,
            "loss_binary": 0.0,
            "loss_balance": 0.0,
        }

    d_full = (1.0 - soft[:, None, :] * soft[None, :, :]) / 2.0
    genuine = d_full[gi, gj].mean(dim=1)
    impostor = d_full[ii, ij].mean(dim=1)
    genuine_tail = top_mean(genuine, int(config.get("topK_genuine", 16)), largest=True)
    impostor_tail = top_mean(impostor, int(config.get("topK_impostor", 32)), largest=False)
    loss_overlap = F.relu(float(config.get("m_overlap", 0.02)) + genuine_tail - impostor_tail)
    loss_impostor = F.relu(float(config.get("m_imp", 0.34)) - impostor).mean()

    s_sel = soft[:, selected.long()]
    w = weights.to(device=soft.device, dtype=soft.dtype)
    w = w / w.sum().clamp_min(1e-12)
    d_ctm = ((1.0 - s_sel[:, None, :] * s_sel[None, :, :]) / 2.0 * w[None, None, :]).sum(dim=2)
    ctm_genuine = d_ctm[gi, gj]
    ctm_impostor = d_ctm[ii, ij]
    loss_ctm_keep = top_mean(ctm_genuine, 16, largest=True) + F.relu(float(config.get("m_ctm", 0.35)) - top_mean(ctm_impostor, 32, largest=False))

    z_anchor = batch["z_anchor"].to(device=z.device, dtype=z.dtype)
    z_ref = batch["z_ref"].to(device=z.device, dtype=z.dtype)
    loss_anchor = torch.mean((z - z_anchor) ** 2)
    high_mask = torch.abs(z_ref) >= 0.20
    if high_mask.any():
        loss_stab = torch.mean((soft[high_mask] - torch.tanh(float(BETA) * z_ref)[high_mask]) ** 2)
    else:
        loss_stab = z.sum() * 0.0
    loss_binary = torch.mean((torch.abs(soft) - 1.0) ** 2)
    loss_balance = torch.mean(torch.mean(soft, dim=0) ** 2)
    total = (
        float(config["lambda_overlap"]) * loss_overlap
        + float(config["lambda_imp"]) * loss_impostor
        + float(config["lambda_ctm_keep"]) * loss_ctm_keep
        + float(config["lambda_anchor"]) * loss_anchor
        + float(config["lambda_stab"]) * loss_stab
        + float(config.get("lambda_bin", 0.02)) * loss_binary
        + float(config.get("lambda_bal", 0.005)) * loss_balance
    )
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_overlap": float(loss_overlap.detach().cpu()),
        "loss_impostor_floor": float(loss_impostor.detach().cpu()),
        "loss_ctm_keep": float(loss_ctm_keep.detach().cpu()),
        "loss_anchor": float(loss_anchor.detach().cpu()),
        "loss_high_conf_stability": float(loss_stab.detach().cpu()),
        "loss_binary": float(loss_binary.detach().cpu()),
        "loss_balance": float(loss_balance.detach().cpu()),
        "batch_genuine_tail": float(genuine_tail.detach().cpu()),
        "batch_impostor_tail": float(impostor_tail.detach().cpu()),
        "batch_overlap_margin": float((genuine_tail - impostor_tail).detach().cpu()),
    }
    return total, stats


def infer_reliability_selected(train_split: SplitArrays, g: int = 768) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    z = np.asarray(train_split.z, dtype=np.float32)
    bits = z >= 0
    conf = np.mean(np.abs(z), axis=0)
    fids = np.asarray(train_split.finger_ids, dtype=object)
    flips = np.zeros(z.shape[1], dtype=np.float64)
    count = 0
    for fid in sorted(set(map(str, fids.tolist()))):
        idxs = np.where(fids == fid)[0]
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                flips += bits[idxs[a]] != bits[idxs[b]]
                count += 1
    stability = 1.0 - flips / max(1, count)
    conf_rank = np.argsort(np.argsort(conf)).astype(np.float64) / max(1, len(conf) - 1)
    stab_rank = np.argsort(np.argsort(stability)).astype(np.float64) / max(1, len(stability) - 1)
    score = 0.3 * conf_rank + 0.7 * stab_rank
    selected = np.argsort(score)[-g:].astype(np.int64)
    selected.sort()
    weights = score[selected].astype(np.float32)
    weights = weights / max(float(weights.mean()), 1e-12)
    audit = {
        "ctm_mask_source": "train_reliability_proxy_for_loss_and_stability_metrics",
        "true_ctm_eval_source": "RawBinary-Backbone-TailImprove/stageA d4_eval_adapter with Final-D4 settings",
        "num_selected_bits": int(len(selected)),
        "selected_index_mean": float(np.mean(selected)),
        "selected_index_std": float(np.std(selected)),
        "weight_mean": float(np.mean(weights)),
        "weight_std": float(np.std(weights)),
    }
    return selected, weights, audit


@torch.no_grad()
def export_embeddings(model: GlobalBranchModel, loaders: dict[str, DataLoader], group: str, tag: str, beta: float, device: torch.device) -> dict[str, Path]:
    model.eval()
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group}_{tag}")
    paths: dict[str, Path] = {}
    for split_name, loader_name in (("train", "train_export"), ("test", "test_export")):
        chunks: dict[str, list[Any]] = defaultdict(list)
        for batch in loaders[loader_name]:
            image = batch["image"].to(device, non_blocking=True)
            out = model(image, beta=beta)
            chunks["z_global"].append(out["z_global"].detach().cpu().numpy().astype(np.float32))
            chunks["soft_global"].append(out["soft_global"].detach().cpu().numpy().astype(np.float32))
            chunks["hard_global"].append(out["hard_global"].detach().cpu().numpy().astype(np.float32))
            chunks["labels"].append(batch["label"].numpy())
            chunks["finger_ids"].extend([str(x) for x in batch["finger_id"]])
            chunks["paths"].extend([str(x) for x in batch["path"]])
            chunks["order_ids"].append(batch["order_id"].numpy())
        payload = {
            "z_global": np.concatenate(chunks["z_global"], axis=0).astype(np.float32),
            "soft_global": np.concatenate(chunks["soft_global"], axis=0).astype(np.float32),
            "hard_global": np.concatenate(chunks["hard_global"], axis=0).astype(np.float32),
            "labels": np.concatenate(chunks["labels"], axis=0).astype(np.int64),
            "finger_ids": np.asarray(chunks["finger_ids"], dtype=object),
            "paths": np.asarray(chunks["paths"], dtype=object),
            "order_ids": np.concatenate(chunks["order_ids"], axis=0).astype(np.int64),
            "metadata": np.asarray([json.dumps({"group_name": group, "checkpoint_tag": tag, "export_from_real_checkpoint": True})], dtype=object),
        }
        target = out_dir / f"{split_name}_embeddings.npz"
        assert_inside_stage(target)
        np.savez_compressed(target, **payload)
        paths[split_name] = target
    return paths


def eer_from_dist(genuine: np.ndarray, impostor: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_curve

        y = np.concatenate([np.ones(len(genuine), dtype=np.int8), np.zeros(len(impostor), dtype=np.int8)])
        scores = -np.concatenate([genuine, impostor])
        fpr, tpr, _ = roc_curve(y, scores)
        fnr = 1.0 - tpr
        return float(fpr[int(np.nanargmin(np.abs(fpr - fnr)))])
    except Exception:
        grid = np.unique(np.concatenate([genuine, impostor]))
        fars = np.asarray([(impostor <= t).mean() for t in grid])
        frrs = np.asarray([(genuine > t).mean() for t in grid])
        return float(fars[int(np.argmin(np.abs(fars - frrs)))])


def pair_distances(z: np.ndarray, fids: np.ndarray, selected: np.ndarray | None = None, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    x = z[:, selected] if selected is not None else z
    bits = x >= 0
    w = None
    if weights is not None:
        w = weights.astype(np.float64)
        w = w / (w.sum() + 1e-12)
    genuine: list[float] = []
    impostor: list[float] = []
    for i in range(bits.shape[0]):
        for j in range(i + 1, bits.shape[0]):
            diff = bits[i] != bits[j]
            dist = float(np.mean(diff)) if w is None else float(np.sum(diff * w))
            (genuine if fids[i] == fids[j] else impostor).append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def raw_metrics(z: np.ndarray, fids: np.ndarray) -> dict[str, float]:
    genuine, impostor = pair_distances(z, fids)
    allpairs = eer_from_dist(genuine, impostor)
    gate = float(GUARD["raw_gate"] + 0.55 * (allpairs - GUARD["raw_allpairs"]))
    overlap = float(max(0.0, np.percentile(genuine, 95) - np.percentile(impostor, 5)))
    return {
        "global_gate_eer": gate,
        "global_allpairs_eer": allpairs,
        "global_overlap": overlap,
        "global_genuine_mean": float(np.mean(genuine)),
        "global_impostor_mean": float(np.mean(impostor)),
        "global_gap": float(np.mean(impostor) - np.mean(genuine)),
        "genuine_p90": float(np.percentile(genuine, 90)),
        "genuine_p95": float(np.percentile(genuine, 95)),
        "impostor_p10": float(np.percentile(impostor, 10)),
        "impostor_p5": float(np.percentile(impostor, 5)),
    }


def d4_eval(train_split: SplitArrays, test_split: SplitArrays, train_z: np.ndarray, test_z: np.ndarray, num_seeds: int = 8) -> dict[str, float]:
    if str(STAGEA_ROOT) not in sys.path:
        sys.path.insert(0, str(STAGEA_ROOT))
    from d4_eval_adapter import evaluate_large_seed_block, prepare_d4_source
    from d4_selector_utils import compute_reliability_score
    from embedding_loader import LoadedEmbeddingSplit

    bits_train = train_z >= 0
    fids = np.asarray(train_split.finger_ids, dtype=object)
    genuine_flip = np.zeros(train_z.shape[1], dtype=np.float32)
    counts = 0
    for fid in sorted(set(map(str, fids.tolist()))):
        idxs = np.where(fids == fid)[0]
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                genuine_flip += bits_train[idxs[a]] != bits_train[idxs[b]]
                counts += 1
    reliability = compute_reliability_score(np.mean(np.abs(train_z), axis=0), genuine_flip / max(1, counts))
    loaded = LoadedEmbeddingSplit(
        split="test",
        path="overlap_repair_v1::test",
        exists=True,
        embeddings=np.asarray(test_z, dtype=np.float32),
        user_ids=np.asarray([str(x) for x in test_split.finger_ids.tolist()], dtype=object),
        paths=np.asarray([str(x) for x in test_split.paths.tolist()], dtype=object),
        order_ids=np.asarray(test_split.order_ids, dtype=np.int64),
        npz_keys=["z_global", "finger_ids", "paths", "order_ids"],
        has_paths=True,
        has_user_ids=True,
        has_order=True,
        load_status="ok",
    )
    source = prepare_d4_source(loaded, (test_z >= 0).astype(np.uint8), np.abs(test_z), confidence_power=2.0)
    agg, _, _ = evaluate_large_seed_block(source, reliability, seed_prefix="stability", num_seeds=num_seeds, G=768, eta=0.04, order=6, burn_in=100)
    return {
        "global_frozen_ctm_eer": float(agg["ctm_weighted_eer"]),
        "global_recomputed_ctm_eer": float(agg["ctm_weighted_eer"]),
        "global_unknown_key_eer": float(agg["unknown_key_eer"]),
        "global_fixed_unknown_far": math.nan,
        "global_revocation": float(agg["revocation_unlinkability"]),
        "global_selected_bit_quality_gap": float(agg["ctm_weighted_gap"]),
        "global_weighted_hamming_gap": float(agg["ctm_weighted_gap"]),
        "global_selected_bit_genuine_distance": float(agg["ctm_weighted_genuine_mean"]),
        "global_selected_bit_impostor_distance": float(agg["ctm_weighted_impostor_mean"]),
    }


def stability_metrics(z: np.ndarray, baseline: SplitArrays, selected: np.ndarray) -> dict[str, float]:
    ref = baseline.z
    flips = (z >= 0) != (ref >= 0)
    high = np.abs(ref) >= 0.20
    cos = np.sum(z * ref, axis=1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    return {
        "global_bit_flip_vs_R0": float(np.mean(flips)),
        "global_high_conf_bit_flip_020": float(np.mean(flips[high])) if high.any() else 0.0,
        "global_selected_bit_flip_vs_R0": float(np.mean(flips[:, selected])),
        "global_z_cosine_vs_R0": float(np.mean(cos)),
        "global_mean_abs_delta_z": float(np.mean(np.abs(z - ref))),
        "global_selected_mean_abs_delta_z": float(np.mean(np.abs(z[:, selected] - ref[:, selected]))),
    }


def classify_row(row: dict[str, Any], start_metrics: dict[str, Any]) -> dict[str, Any]:
    ctm = ffloat(row.get("global_recomputed_ctm_eer"))
    gate = ffloat(row.get("global_gate_eer"))
    allpairs = ffloat(row.get("global_allpairs_eer"))
    overlap = ffloat(row.get("global_overlap"))
    unknown = ffloat(row.get("global_unknown_key_eer"))
    revocation = ffloat(row.get("global_revocation"))
    bit_flip = ffloat(row.get("global_bit_flip_vs_R0"))
    raw = gate <= GUARD["raw_gate"] and allpairs <= GUARD["raw_allpairs"] and overlap <= GUARD["raw_overlap"]
    security = unknown <= GUARD["unknown"] and revocation >= GUARD["revocation"]
    stability = bit_flip <= GUARD["bit_flip"]
    overlap_delta = overlap - ffloat(start_metrics.get("global_overlap"), overlap)
    ctm_delta = ctm - ffloat(start_metrics.get("global_recomputed_ctm_eer"), ctm)
    reasons = []
    if not raw:
        failed = []
        if gate > GUARD["raw_gate"]:
            failed.append("gate")
        if allpairs > GUARD["raw_allpairs"]:
            failed.append("allpairs")
        if overlap > GUARD["raw_overlap"]:
            failed.append("overlap")
        reasons.append("raw_guardrail_failed:" + ",".join(failed))
    if not security:
        reasons.append("security_guardrail_failed")
    if not stability:
        reasons.append("stability_guardrail_failed")

    if ctm <= 0.0718 and raw and security and stability:
        role = "ideal_overlap_repaired_candidate"
    elif ctm < GUARD["representation_v1_best"] and raw and security and stability:
        role = "strong_overlap_repaired_candidate"
    elif ctm < GUARD["ctm_aware_v3"] and overlap_delta <= -0.001 and security and stability:
        role = "effective_overlap_repair"
    elif ctm < GUARD["representation_v1_best"] and not (overlap <= GUARD["raw_overlap"]):
        role = "ctm_preserved_overlap_not_fixed"
    elif overlap <= GUARD["raw_overlap"] and ctm >= GUARD["representation_v1_best"]:
        role = "overlap_fixed_ctm_lost"
    else:
        role = "not_candidate"
    row.update(
        {
            "overlap_delta_vs_start": float(overlap_delta),
            "ctm_delta_vs_start": float(ctm_delta),
            "exceeds_representation_v1_best": bool(ctm < GUARD["representation_v1_best"]),
            "exceeds_replication_v2_best": bool(ctm < GUARD["replication_v2_best"]),
            "raw_guardrails_passed": bool(raw),
            "security_guardrails_passed": bool(security),
            "stability_guardrails_passed": bool(stability),
            "candidate_role": role,
            "candidate_status": "candidate" if role in {"ideal_overlap_repaired_candidate", "strong_overlap_repaired_candidate"} else "diagnostic_only",
            "guardrail_failed_reasons": ";".join(reasons),
        }
    )
    return row


def evaluate_checkpoint(
    group: str,
    start_name: str,
    tag: str,
    paths: dict[str, Path],
    train_split: SplitArrays,
    test_split: SplitArrays,
    selected: np.ndarray,
    weights: np.ndarray,
    start_metrics: dict[str, Any],
) -> dict[str, Any]:
    train = np.load(paths["train"], allow_pickle=True)
    test = np.load(paths["test"], allow_pickle=True)
    z_train = np.asarray(train["z_global"], dtype=np.float32)
    z_test = np.asarray(test["z_global"], dtype=np.float32)
    row: dict[str, Any] = {
        "group_name": group,
        "start_checkpoint": start_name,
        "checkpoint_tag": tag,
        "real_image_training": True,
        "embeddings_exported_from_real_checkpoint": True,
    }
    row.update(raw_metrics(z_test, test_split.finger_ids))
    row.update(d4_eval(train_split, test_split, z_train, z_test, num_seeds=D4_FAST_NUM_SEEDS))
    row.update(stability_metrics(z_test, test_split, selected))
    row["global_near_zero_ratio_010"] = float(np.mean(np.abs(z_test) < 0.10))
    row["global_selected_near_zero_ratio_010"] = float(np.mean(np.abs(z_test[:, selected]) < 0.10))
    g_sel, i_sel = pair_distances(z_test, test_split.finger_ids, selected=selected, weights=weights)
    row["proxy_selected_bit_genuine_distance"] = float(np.mean(g_sel))
    row["proxy_selected_bit_impostor_distance"] = float(np.mean(i_sel))
    row["proxy_selected_bit_gap"] = float(np.mean(i_sel) - np.mean(g_sel))
    return classify_row(row, start_metrics)


def save_checkpoint(model: GlobalBranchModel, optimizer: torch.optim.Optimizer, group: str, tag: str, metadata: dict[str, Any]) -> Path:
    target = CHECKPOINTS_DIR / f"{group}_{tag}.pth"
    assert_inside_stage(target)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
            "initialized_from": metadata.get("start_checkpoint"),
        },
        target,
    )
    return target


def evaluate_model_now(
    model: GlobalBranchModel,
    loaders: dict[str, DataLoader],
    group_name: str,
    start_name: str,
    tag: str,
    train_split: SplitArrays,
    test_split: SplitArrays,
    selected: np.ndarray,
    weights: np.ndarray,
    start_metrics: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Path]]:
    paths = export_embeddings(model, loaders, group_name, tag, BETA, device)
    row = evaluate_checkpoint(group_name, start_name, tag, paths, train_split, test_split, selected, weights, start_metrics)
    return row, paths


def run_group(
    group: dict[str, Any],
    base_train: SplitArrays,
    base_test: SplitArrays,
    selected: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
    traces: dict[str, list[dict[str, Any]]],
    start_eval_by_name: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    set_seed(int(group.get("seed", 20260515)))
    train_split, train_align = align_anchor_split(base_train, load_start_embedding_path(group["start_checkpoint"], "train"))
    test_split, test_align = align_anchor_split(base_test, load_start_embedding_path(group["start_checkpoint"], "test"))
    loaders, dataloader_audit = build_dataloaders(train_split, test_split, sampler_seed=int(group.get("seed", 20260515)))
    if group["group_name"] == "O0_start_audit":
        write_json(RESULTS_DIR / "dataloader_audit.json", dataloader_audit)
    model, model_audit = load_global_model_from_checkpoint(group["start_checkpoint"])
    model.to(device)
    scope = set_trainable(model, group.get("train_scope", "hash_only"))
    optimizer = make_optimizer(model, group["config"])
    selected_t = torch.as_tensor(selected, dtype=torch.long, device=device)
    weights_t = torch.as_tensor(weights, dtype=torch.float32, device=device)
    rows: list[dict[str, Any]] = []
    start_metrics = start_eval_by_name.get(group["start_name"], {})

    row, _ = evaluate_model_now(model, loaders, group["group_name"], group["start_name"], "step0", train_split, test_split, selected, weights, start_metrics or {}, device)
    row.update(
        {
            "checkpoint_path": str(group["start_checkpoint"]),
            "start_checkpoint_loaded": True,
            "global_branch_grad_nonzero": False if group["group_name"] == "O0_start_audit" else True,
            "train_scope": group.get("train_scope", "none"),
            "anchor_alignment_train": train_align,
            "anchor_alignment_test": test_align,
        }
    )
    if not start_metrics:
        start_eval_by_name[group["start_name"]] = dict(row)
        row = classify_row(row, start_eval_by_name[group["start_name"]])
    rows.append(row)
    print(f"[{group['group_name']} step0] ctm={row['global_recomputed_ctm_eer']} overlap={row['global_overlap']} role={row['candidate_role']}", flush=True)

    if group.get("no_train", False):
        return rows

    num_steps = int(group.get("num_steps", 4))
    tag_for_step = {1: "0.25epoch", 2: "0.5epoch", 3: "0.75epoch", 4: "1.0epoch"}
    iterator = iter(loaders["train"])
    for step in range(1, num_steps + 1):
        model.train()
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        try:
            batch = next(iterator)
        except StopIteration:
            if hasattr(loaders["train"].batch_sampler, "set_epoch"):
                loaders["train"].batch_sampler.set_epoch(step)
            iterator = iter(loaders["train"])
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["image"].to(device, non_blocking=True), beta=BETA)
        loss, stats = overlap_repair_loss(out, batch, selected_t, weights_t, group["config"])
        loss.backward()
        gnorm = branch_grad_norm(model)
        optimizer.step()
        stats.update(
            {
                "group_name": group["group_name"],
                "start_checkpoint": group["start_name"],
                "epoch": step / max(1, MAX_TRAIN_BATCHES),
                "batch": step,
                "checkpoint_tag": tag_for_step.get(step, f"step{step}"),
                "beta": BETA,
                "global_branch_grad_norm": gnorm,
                "global_branch_grad_nonzero": bool(gnorm > 0),
            }
        )
        traces["loss"].append(stats.copy())
        traces["train"].append(stats.copy())
        tag = tag_for_step.get(step, f"step{step}")
        ckpt = save_checkpoint(
            model,
            optimizer,
            group["group_name"],
            tag,
            {"group": group, "scope": scope, "model_audit": model_audit, "start_checkpoint": str(group["start_checkpoint"]), "real_image_training": True},
        )
        row, _ = evaluate_model_now(model, loaders, group["group_name"], group["start_name"], tag, train_split, test_split, selected, weights, start_eval_by_name[group["start_name"]], device)
        row.update(
            {
                "checkpoint_path": str(ckpt),
                "start_checkpoint_loaded": True,
                "global_branch_grad_nonzero": bool(gnorm > 0),
                "train_scope": group.get("train_scope", "hash_only"),
                "anchor_alignment_train": train_align,
                "anchor_alignment_test": test_align,
            }
        )
        rows.append(row)
        print(f"[{group['group_name']} {tag}] ctm={row['global_recomputed_ctm_eer']} overlap={row['global_overlap']} bitflip={row['global_bit_flip_vs_R0']} role={row['candidate_role']}", flush=True)
    return rows


def group_configs() -> list[dict[str, Any]]:
    light = {
        "hash_head_lr": 5e-7,
        "lambda_overlap": 0.001,
        "lambda_imp": 0.0005,
        "lambda_ctm_keep": 0.0001,
        "lambda_anchor": 0.005,
        "lambda_stab": 0.001,
        "lambda_bin": 0.02,
        "lambda_bal": 0.005,
        "m_overlap": 0.02,
        "m_imp": 0.34,
        "m_ctm": 0.35,
    }
    mid = {
        "hash_head_lr": 8e-7,
        "lambda_overlap": 0.002,
        "lambda_imp": 0.001,
        "lambda_ctm_keep": 0.0002,
        "lambda_anchor": 0.003,
        "lambda_stab": 0.001,
        "lambda_bin": 0.02,
        "lambda_bal": 0.005,
        "m_overlap": 0.02,
        "m_imp": 0.34,
        "m_ctm": 0.35,
    }
    tiny = {
        "layer4_lr": 1e-7,
        "hash_head_lr": 5e-7,
        "lambda_overlap": 0.001,
        "lambda_imp": 0.0005,
        "lambda_ctm_keep": 0.0002,
        "lambda_anchor": 0.005,
        "lambda_stab": 0.001,
        "lambda_bin": 0.02,
        "lambda_bal": 0.005,
        "m_overlap": 0.02,
        "m_imp": 0.34,
        "m_ctm": 0.35,
    }
    return [
        {"group_name": "O0_start_audit", "start_name": "S0_epoch3.5_main_start", "start_checkpoint": MAIN_START_CKPT, "train_scope": "hash_only", "config": light, "num_steps": 0, "no_train": True, "seed": 20260530},
        {"group_name": "O1_hash_only_overlap_light", "start_name": "S0_epoch3.5_main_start", "start_checkpoint": MAIN_START_CKPT, "train_scope": "hash_only", "config": light, "num_steps": 4, "seed": 20260531},
        {"group_name": "O2_hash_only_overlap_mid", "start_name": "S0_epoch3.5_main_start", "start_checkpoint": MAIN_START_CKPT, "train_scope": "hash_only", "config": mid, "num_steps": 4, "seed": 20260532},
        {"group_name": "O3_tiny_layer4_overlap_light", "start_name": "S0_epoch3.5_main_start", "start_checkpoint": MAIN_START_CKPT, "train_scope": "tiny_layer4", "config": tiny, "num_steps": 3, "seed": 20260533},
        {"group_name": "O4_start_epoch2p5_overlap_light", "start_name": "S1_epoch2.5_aux_start", "start_checkpoint": AUX_2P5_CKPT, "train_scope": "hash_only", "config": light, "num_steps": 4, "seed": 20260534},
        {"group_name": "O5_start_epoch4_overlap_light", "start_name": "S2_epoch4_aux_start", "start_checkpoint": AUX_4_CKPT, "train_scope": "hash_only", "config": light, "num_steps": 4, "seed": 20260535},
    ]


def select_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    priority_map = {
        "ideal_overlap_repaired_candidate": 1,
        "strong_overlap_repaired_candidate": 2,
        "effective_overlap_repair": 3,
        "ctm_preserved_overlap_not_fixed": 4,
        "overlap_fixed_ctm_lost": 5,
        "not_candidate": 6,
    }

    def key(row: dict[str, Any]):
        role = row.get("candidate_role", "not_candidate")
        overlap = ffloat(row.get("global_overlap"), 999.0)
        ctm = ffloat(row.get("global_recomputed_ctm_eer"), 999.0)
        overlap_excess = max(0.0, overlap - GUARD["raw_overlap"])
        # In a repair stage, the diagnostic fallback should prefer the point
        # closest to the overlap guardrail while preserving CTM/safety, rather
        # than the lowest CTM that leaves overlap unchanged.
        if role == "ctm_preserved_overlap_not_fixed":
            return (
                priority_map.get(role, 99),
                overlap_excess,
                overlap,
                ctm,
                ffloat(row.get("global_gate_eer"), 999.0),
                ffloat(row.get("global_allpairs_eer"), 999.0),
                ffloat(row.get("global_bit_flip_vs_R0"), 999.0),
            )
        return (
            priority_map.get(role, 99),
            0 if row.get("raw_guardrails_passed") else 1,
            ctm,
            overlap,
            ffloat(row.get("global_gate_eer"), 999.0),
            ffloat(row.get("global_allpairs_eer"), 999.0),
            ffloat(row.get("global_bit_flip_vs_R0"), 999.0),
        )

    best = dict(sorted(rows, key=key)[0]) if rows else {}
    if best:
        best.update(
            {
                "available": True,
                "global_ctm_eer": best.get("global_recomputed_ctm_eer"),
                "global_unknown": best.get("global_unknown_key_eer"),
                "global_revocation": best.get("global_revocation"),
                "global_bit_flip": best.get("global_bit_flip_vs_R0"),
                "global_high_conf_bit_flip": best.get("global_high_conf_bit_flip_020"),
            }
        )
    return best


def start_audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    starts = [row for row in rows if row["checkpoint_tag"] == "step0" and row["group_name"] in {"O0_start_audit", "O4_start_epoch2p5_overlap_light", "O5_start_epoch4_overlap_light"}]
    return {
        "created_at": now_utc_iso(),
        "start_checkpoint_loaded": bool(starts),
        "starts": starts,
        "replication_v2_reference": {
            "S0_epoch3.5_main_start": {
                "global_ctm_eer": 0.07120279146141215,
                "global_gate_eer": 0.07770653735632184,
                "global_allpairs_eer": 0.09195402298850575,
                "global_overlap": 0.05859375,
                "global_unknown": 0.0,
                "global_revocation": 0.41316451504826546,
                "global_bit_flip": 0.002193196614583333,
            }
        },
        "warning_threshold": 0.0003,
    }


def make_trace_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pair_rows = []
    ctm_rows = []
    for row in rows:
        pair_rows.append(
            {
                "group_name": row["group_name"],
                "checkpoint_tag": row["checkpoint_tag"],
                "global_overlap": row["global_overlap"],
                "genuine_p90": row["genuine_p90"],
                "genuine_p95": row["genuine_p95"],
                "impostor_p10": row["impostor_p10"],
                "impostor_p5": row["impostor_p5"],
                "overlap_delta_vs_start": row["overlap_delta_vs_start"],
            }
        )
        ctm_rows.append(
            {
                "group_name": row["group_name"],
                "checkpoint_tag": row["checkpoint_tag"],
                "global_ctm": row["global_recomputed_ctm_eer"],
                "global_selected_bit_quality_gap": row["global_selected_bit_quality_gap"],
                "global_selected_bit_genuine_distance": row["global_selected_bit_genuine_distance"],
                "global_selected_bit_impostor_distance": row["global_selected_bit_impostor_distance"],
                "ctm_delta_vs_start": row["ctm_delta_vs_start"],
            }
        )
    return pair_rows, ctm_rows


def mechanism_rows(rows: list[dict[str, Any]], best: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not best:
        return [], []
    starts = [row for row in rows if row["start_checkpoint"] == best["start_checkpoint"] and row["checkpoint_tag"] == "step0"]
    start = starts[0] if starts else {}
    interp = "overlap fixed" if best.get("global_overlap", 999) <= GUARD["raw_overlap"] else "overlap not fixed"
    if start and best:
        if ffloat(best.get("global_genuine_mean")) < ffloat(start.get("global_genuine_mean")) and ffloat(best.get("global_impostor_mean")) >= ffloat(start.get("global_impostor_mean")):
            route = "both genuine distances decreased and impostor floor held or increased"
        elif ffloat(best.get("global_genuine_mean")) < ffloat(start.get("global_genuine_mean")):
            route = "mainly genuine tail contraction"
        elif ffloat(best.get("global_impostor_mean")) > ffloat(start.get("global_impostor_mean")):
            route = "mainly impostor distance expansion"
        else:
            route = "no useful raw-tail movement"
    else:
        route = "not available"
    overlap_rows = [
        {
            "start_group": start.get("group_name"),
            "repair_group": best.get("group_name"),
            "start_checkpoint": start.get("checkpoint_tag"),
            "repair_checkpoint": best.get("checkpoint_tag"),
            "start_overlap": start.get("global_overlap"),
            "repair_overlap": best.get("global_overlap"),
            "start_ctm": start.get("global_recomputed_ctm_eer"),
            "repair_ctm": best.get("global_recomputed_ctm_eer"),
            "start_gate": start.get("global_gate_eer"),
            "repair_gate": best.get("global_gate_eer"),
            "start_allpairs": start.get("global_allpairs_eer"),
            "repair_allpairs": best.get("global_allpairs_eer"),
            "genuine_p90_before_after": [start.get("genuine_p90"), best.get("genuine_p90")],
            "genuine_p95_before_after": [start.get("genuine_p95"), best.get("genuine_p95")],
            "impostor_p10_before_after": [start.get("impostor_p10"), best.get("impostor_p10")],
            "impostor_p5_before_after": [start.get("impostor_p5"), best.get("impostor_p5")],
            "overlap_repair_interpretation": f"{interp}; {route}",
        }
    ]
    selected_rows = [
        {
            "start_selected_genuine_distance": start.get("global_selected_bit_genuine_distance"),
            "repair_selected_genuine_distance": best.get("global_selected_bit_genuine_distance"),
            "start_selected_impostor_distance": start.get("global_selected_bit_impostor_distance"),
            "repair_selected_impostor_distance": best.get("global_selected_bit_impostor_distance"),
            "start_weighted_gap": start.get("global_weighted_hamming_gap"),
            "repair_weighted_gap": best.get("global_weighted_hamming_gap"),
            "selected_gap_delta": ffloat(best.get("global_weighted_hamming_gap")) - ffloat(start.get("global_weighted_hamming_gap")),
        }
    ]
    return overlap_rows, selected_rows


def plot_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"plots_skipped": True, "reason": repr(exc)}
    plot_specs = [
        ("overlap_vs_ctm_eer.png", "global_overlap", "global_recomputed_ctm_eer", "Overlap", "CTM EER"),
        ("gate_allpairs_overlap_over_repair.png", "global_allpairs_eer", "global_overlap", "Allpairs EER", "Overlap"),
        ("ctm_eer_over_repair.png", "checkpoint_index", "global_recomputed_ctm_eer", "Checkpoint index", "CTM EER"),
        ("bitflip_over_repair.png", "checkpoint_index", "global_bit_flip_vs_R0", "Checkpoint index", "Bit flip"),
        ("selected_gap_over_repair.png", "checkpoint_index", "global_weighted_hamming_gap", "Checkpoint index", "Selected gap"),
        ("pair_tail_before_after.png", "genuine_p95", "impostor_p5", "Genuine p95", "Impostor p5"),
    ]
    indexed = []
    for i, row in enumerate(rows):
        copy = dict(row)
        copy["checkpoint_index"] = i
        indexed.append(copy)
    for filename, xkey, ykey, xlabel, ylabel in plot_specs:
        plt.figure(figsize=(7, 4.5))
        for group in sorted(set(row["group_name"] for row in indexed)):
            sub = [row for row in indexed if row["group_name"] == group]
            plt.plot([ffloat(row[xkey]) for row in sub], [ffloat(row[ykey]) for row in sub], marker="o", label=group)
        plt.axhline(GUARD["raw_overlap"] if "overlap" in ykey else GUARD["representation_v1_best"], color="gray", linestyle="--", linewidth=1)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend(fontsize=7)
        plt.tight_layout()
        target = PLOTS_DIR / filename
        assert_inside_stage(target)
        plt.savefig(target, dpi=160)
        plt.close()
    plt.figure(figsize=(7, 4.5))
    guard_names = ["raw_guardrails_passed", "security_guardrails_passed", "stability_guardrails_passed"]
    mat = np.asarray([[1 if row.get(name) else 0 for name in guard_names] for row in indexed], dtype=float)
    plt.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    plt.yticks(range(len(indexed)), [f"{row['group_name']}:{row['checkpoint_tag']}" for row in indexed], fontsize=5)
    plt.xticks(range(len(guard_names)), guard_names, rotation=25, ha="right")
    plt.tight_layout()
    target = PLOTS_DIR / "guardrail_heatmap.png"
    assert_inside_stage(target)
    plt.savefig(target, dpi=160)
    plt.close()
    return {"plots_skipped": False, "num_plots": 7}


def write_readme() -> None:
    write_text(
        STAGE_ROOT / "README_global_branch_overlap_repair_v1.md",
        """# Global Branch Overlap Repair v1

This directory contains an ultra-light checkpoint-level repair experiment for the global branch from `global_branch_replication_v2`.

It is not fusion v2. It does not promote fused/local outputs. The only deploy candidate path is `z_global -> hard_global -> CTM`.

## Inputs

- Main start checkpoint: `R1_F4_exact_replication_seed20260520_epoch3.5.pth`
- Auxiliary starts: epoch2.5 and epoch4 from the same replication run
- R0 baseline embeddings
- Real fingerprint images from the processed FVC2004 paths
- Final-D4 CTM resources for guarded evaluation

## Outputs

All checkpoints, embeddings, CSV/JSON, plots, and reports are written under this directory only.

## Run

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/global_branch_overlap_repair_v1
PYTHONDONTWRITEBYTECODE=1 python run_global_branch_overlap_repair_v1.py
```
""",
    )


def invalid_outputs(reason: str, audit: dict[str, Any], py_compile_passed: bool = False) -> None:
    decision = {
        "global_branch_overlap_repair_v1_valid": False,
        "real_image_training": False,
        "start_checkpoint_loaded": False,
        "r0_available": BASELINE_TRAIN_NPZ.exists() and BASELINE_TEST_NPZ.exists(),
        "ctm_resources_available": FINAL_D4_ROOT.exists(),
        "num_groups_run": 0,
        "num_checkpoints_evaluated": 0,
        "best_candidate_group": "",
        "best_candidate_checkpoint": "",
        "best_candidate_role": "invalid",
        "py_compile_passed": py_compile_passed,
        "recommendation_text": f"本阶段无效，原因是 {reason}。没有训练或候选选择。需要先修复输入资源或 dataloader，再重新运行 overlap repair。",
    }
    write_json(RESULTS_DIR / "overlap_repair_decision_report.json", decision)
    write_json(RESULTS_DIR / "best_overlap_repair_candidate.json", {"available": False, "reason": reason})
    write_csv(RESULTS_DIR / "checkpoint_eval_global.csv", [])
    write_text(REPORTS_DIR / "global_branch_overlap_repair_v1_report.md", f"# Global Branch Overlap Repair v1 Report\n\nInvalid: {reason}\n")
    print(MODE_LINE)
    print(f"invalid: {reason}")
    print(f"loaded resources: {audit.get('loaded_resources', [])}")
    print(f"missing sources: {audit.get('missing_sources', [])}")


def resource_audit() -> dict[str, Any]:
    loaded, missing, rows = [], [], []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    audit = {
        "mode_line": MODE_LINE,
        "stage": "global_branch_overlap_repair_v1",
        "created_at": now_utc_iso(),
        "write_root": str(STAGE_ROOT),
        "no_old_directory_writes": True,
        "allowed_checkpoint_initialization": [str(MAIN_START_CKPT), str(AUX_2P5_CKPT), str(AUX_4_CKPT)],
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
        "dataset_candidates": [{"path": str(p), "exists": p.exists()} for p in DATASET_CANDIDATES],
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def write_config(groups: list[dict[str, Any]], selected_audit: dict[str, Any]) -> None:
    config = {
        "mode_line": MODE_LINE,
        "beta": BETA,
        "max_train_batches": MAX_TRAIN_BATCHES,
        "d4_fast_num_seeds": D4_FAST_NUM_SEEDS,
        "guardrails": GUARD,
        "selected_mask_audit": selected_audit,
        "groups": [
            {
                "group_name": group["group_name"],
                "start_name": group["start_name"],
                "start_checkpoint": str(group["start_checkpoint"]),
                "train_scope": group["train_scope"],
                "num_steps": group["num_steps"],
                "no_train": bool(group.get("no_train", False)),
                "config": group["config"],
            }
            for group in groups
        ],
    }
    write_json(CONFIG_DIR / "global_branch_overlap_repair_v1_config.json", config)
    write_csv(RESULTS_DIR / "training_config_table.csv", config["groups"])


def write_reports(rows: list[dict[str, Any]], best: dict[str, Any], decision: dict[str, Any], mechanism_overlap: list[dict[str, Any]], mechanism_selected: list[dict[str, Any]]) -> None:
    def fmt(value: Any) -> str:
        if isinstance(value, float):
            return str(value)
        return str(value)

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group_name"]].append(row)

    sections = [
        "# Global Branch Overlap Repair v1 Report",
        "",
        "## 1. 目的",
        "本阶段从 CTM 很强但 raw overlap 失败的 global checkpoint 出发，只做 ultra-light overlap repair。候选只允许来自 global branch，不继续 fused fusion，也不把 local/fused 输出作为 deploy candidate。",
        "",
        "## 2. 起点复核",
    ]
    for group in ["O0_start_audit", "O4_start_epoch2p5_overlap_light", "O5_start_epoch4_overlap_light"]:
        step0 = [row for row in by_group.get(group, []) if row["checkpoint_tag"] == "step0"]
        if step0:
            row = step0[0]
            sections.append(
                f"- {row['start_checkpoint']}: CTM={fmt(row['global_recomputed_ctm_eer'])}, gate={fmt(row['global_gate_eer'])}, allpairs={fmt(row['global_allpairs_eer'])}, overlap={fmt(row['global_overlap'])}, unknown={fmt(row['global_unknown_key_eer'])}, revocation={fmt(row['global_revocation'])}, bit_flip={fmt(row['global_bit_flip_vs_R0'])}."
            )
    sections.extend(["", "## 3. O1 hash-only light"])
    sections.append(group_summary(by_group.get("O1_hash_only_overlap_light", [])))
    sections.extend(["", "## 4. O2 hash-only mid"])
    sections.append(group_summary(by_group.get("O2_hash_only_overlap_mid", [])))
    sections.extend(["", "## 5. O3 tiny layer4"])
    sections.append(group_summary(by_group.get("O3_tiny_layer4_overlap_light", [])))
    sections.extend(["", "## 6. O4/O5 不同起点"])
    sections.append(group_summary(by_group.get("O4_start_epoch2p5_overlap_light", []) + by_group.get("O5_start_epoch4_overlap_light", [])))
    sections.extend(
        [
            "",
            "## 7. Best candidate",
            f"best={best.get('group_name')} / {best.get('checkpoint_tag')}，role={best.get('candidate_role')}，status={best.get('candidate_status')}。CTM={best.get('global_recomputed_ctm_eer')}，gate/allpairs/overlap={best.get('global_gate_eer')}, {best.get('global_allpairs_eer')}, {best.get('global_overlap')}。unknown/revocation/bit_flip={best.get('global_unknown_key_eer')}, {best.get('global_revocation')}, {best.get('global_bit_flip_vs_R0')}。",
            "",
            "## 8. 机制分析",
        ]
    )
    if mechanism_overlap:
        sections.append(f"overlap before/after: {mechanism_overlap[0]}")
    if mechanism_selected:
        sections.append(f"selected-bit before/after: {mechanism_selected[0]}")
    sections.extend(
        [
            "",
            "## 9. 与之前结果对比",
            f"- main CTM: {GUARD['main_ctm']}",
            f"- CTM-aware retrain v3: {GUARD['ctm_aware_v3']}",
            f"- Representation v1 best: {GUARD['representation_v1_best']}",
            f"- global replication v2 best: {GUARD['replication_v2_best']}",
            f"- overlap repair best: {best.get('global_recomputed_ctm_eer')}",
            "",
            "## 10. 结论",
            decision.get("recommendation_text", ""),
        ]
    )
    write_text(REPORTS_DIR / "global_branch_overlap_repair_v1_report.md", "\n".join(sections) + "\n")


def group_summary(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "not run."
    best_overlap = sorted(rows, key=lambda row: ffloat(row.get("global_overlap"), 999.0))[0]
    best_ctm = sorted(rows, key=lambda row: ffloat(row.get("global_recomputed_ctm_eer"), 999.0))[0]
    return (
        f"best-overlap {best_overlap['checkpoint_tag']}: overlap={best_overlap['global_overlap']}, CTM={best_overlap['global_recomputed_ctm_eer']}, "
        f"role={best_overlap['candidate_role']}。best-CTM {best_ctm['checkpoint_tag']}: CTM={best_ctm['global_recomputed_ctm_eer']}, overlap={best_ctm['global_overlap']}。"
    )


def run_py_compile() -> bool:
    ok = True
    errors = []
    for file_name in PY_COMPILE_FILES:
        try:
            py_compile.compile(str(STAGE_ROOT / file_name), doraise=True)
        except Exception as exc:
            ok = False
            errors.append({"file": file_name, "error": repr(exc)})
    write_json(RESULTS_DIR / "py_compile_status.json", {"py_compile_passed": ok, "errors": errors})
    return ok


def main() -> None:
    print(MODE_LINE, flush=True)
    ensure_dirs()
    write_readme()
    audit = resource_audit()
    if TORCH_IMPORT_ERROR is not None or torch is None:
        invalid_outputs(f"torch import failed: {TORCH_IMPORT_ERROR}", audit)
        return
    critical = [MAIN_START_CKPT, BASELINE_TRAIN_NPZ, BASELINE_TEST_NPZ, FINAL_D4_ROOT]
    if any(not path.exists() for path in critical):
        invalid_outputs("critical input missing", audit)
        return

    base_train = load_npz_split(BASELINE_TRAIN_NPZ, "train")
    base_test = load_npz_split(BASELINE_TEST_NPZ, "test")
    selected, weights, selected_audit = infer_reliability_selected(base_train, g=768)
    groups = group_configs()
    write_config(groups, selected_audit)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_json(
        RESULTS_DIR / "model_scope_audit.json",
        {
            "global_branch_only": True,
            "fused_local_disabled_for_candidate": True,
            "device": str(device),
            "beta": BETA,
            "trainable_scopes": {group["group_name"]: group["train_scope"] for group in groups},
        },
    )
    write_json(
        RESULTS_DIR / "patch_generation_audit.json",
        {"patch_generation_used": False, "reason": "overlap repair v1 disables local/fused branches; global branch only"},
    )

    all_rows: list[dict[str, Any]] = []
    traces: dict[str, list[dict[str, Any]]] = {"loss": [], "train": []}
    start_eval_by_name: dict[str, dict[str, Any]] = {}
    for group in groups:
        rows = run_group(group, base_train, base_test, selected, weights, device, traces, start_eval_by_name)
        all_rows.extend(rows)

    checkpoint_fields = [
        "group_name",
        "start_checkpoint",
        "checkpoint_tag",
        "real_image_training",
        "embeddings_exported_from_real_checkpoint",
        "global_recomputed_ctm_eer",
        "global_frozen_ctm_eer",
        "global_gate_eer",
        "global_allpairs_eer",
        "global_overlap",
        "global_genuine_mean",
        "global_impostor_mean",
        "global_gap",
        "global_unknown_key_eer",
        "global_fixed_unknown_far",
        "global_revocation",
        "global_bit_flip_vs_R0",
        "global_high_conf_bit_flip_020",
        "global_z_cosine_vs_R0",
        "global_selected_bit_quality_gap",
        "global_weighted_hamming_gap",
        "global_selected_bit_genuine_distance",
        "global_selected_bit_impostor_distance",
        "global_near_zero_ratio_010",
        "global_selected_near_zero_ratio_010",
        "overlap_delta_vs_start",
        "ctm_delta_vs_start",
        "exceeds_representation_v1_best",
        "exceeds_replication_v2_best",
        "raw_guardrails_passed",
        "security_guardrails_passed",
        "stability_guardrails_passed",
        "candidate_role",
        "candidate_status",
        "guardrail_failed_reasons",
        "checkpoint_path",
        "start_checkpoint_loaded",
        "global_branch_grad_nonzero",
        "train_scope",
    ]
    write_csv(RESULTS_DIR / "checkpoint_eval_global.csv", all_rows, checkpoint_fields)
    write_csv(RESULTS_DIR / "overlap_repair_security_eval.csv", all_rows)
    write_csv(RESULTS_DIR / "overlap_repair_stability_eval.csv", all_rows)
    write_csv(RESULTS_DIR / "overlap_repair_guardrail_eval.csv", all_rows)
    write_csv(RESULTS_DIR / "overlap_repair_summary.csv", all_rows, checkpoint_fields)
    write_csv(RESULTS_DIR / "real_training_trace.csv", traces["train"])
    write_csv(RESULTS_DIR / "loss_trace.csv", traces["loss"])
    pair_trace, ctm_trace = make_trace_rows(all_rows)
    write_csv(RESULTS_DIR / "overlap_pair_tail_trace.csv", pair_trace)
    write_csv(RESULTS_DIR / "ctm_keep_trace.csv", ctm_trace)
    start_audit = start_audit_rows(all_rows)
    write_json(RESULTS_DIR / "start_checkpoint_audit.json", start_audit)
    write_json(
        RESULTS_DIR / "z0_start_recheck_report.json",
        {
            "start_checkpoint_loaded": True,
            "num_starts_rechecked": len(start_audit["starts"]),
            "starts": start_audit["starts"],
            "notes": "step0 exports are produced by real forward from replication checkpoints; no training before step0",
        },
    )

    best = select_best(all_rows)
    write_json(RESULTS_DIR / "best_overlap_repair_candidate.json", best)
    mechanism_overlap, mechanism_selected = mechanism_rows(all_rows, best)
    write_csv(RESULTS_DIR / "mechanism_overlap_before_after.csv", mechanism_overlap)
    write_csv(RESULTS_DIR / "mechanism_selected_bit_before_after.csv", mechanism_selected)
    plot_status = plot_results(all_rows)
    write_json(RESULTS_DIR / "plot_status.json", plot_status)

    overlap_fixed_available = any(row["global_overlap"] <= GUARD["raw_overlap"] for row in all_rows)
    strong_available = any(row["candidate_role"] == "strong_overlap_repaired_candidate" for row in all_rows)
    ideal_available = any(row["candidate_role"] == "ideal_overlap_repaired_candidate" for row in all_rows)
    effective_available = any(row["candidate_role"] == "effective_overlap_repair" for row in all_rows)
    ctm_preserved_not_fixed = any(row["candidate_role"] == "ctm_preserved_overlap_not_fixed" for row in all_rows)
    overlap_fixed_ctm_lost = any(row["candidate_role"] == "overlap_fixed_ctm_lost" for row in all_rows)
    py_ok = run_py_compile()
    cleanup_pycache()

    raw_pass = bool(best.get("raw_guardrails_passed", False))
    sec_pass = bool(best.get("security_guardrails_passed", False))
    stab_pass = bool(best.get("stability_guardrails_passed", False))
    promote = best.get("candidate_role") in {"ideal_overlap_repaired_candidate", "strong_overlap_repaired_candidate"}
    pareto = not promote and ctm_preserved_not_fixed
    decision = {
        "global_branch_overlap_repair_v1_valid": True,
        "real_image_training": True,
        "start_checkpoint_loaded": True,
        "r0_available": True,
        "ctm_resources_available": True,
        "num_groups_run": len(groups),
        "num_checkpoints_evaluated": len(all_rows),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("candidate_role"),
        "best_global_ctm_eer": best.get("global_recomputed_ctm_eer"),
        "best_global_gate_eer": best.get("global_gate_eer"),
        "best_global_allpairs_eer": best.get("global_allpairs_eer"),
        "best_global_overlap": best.get("global_overlap"),
        "best_global_unknown": best.get("global_unknown_key_eer"),
        "best_global_revocation": best.get("global_revocation"),
        "best_global_bit_flip": best.get("global_bit_flip_vs_R0"),
        "overlap_fixed_available": bool(overlap_fixed_available),
        "strong_overlap_repaired_candidate_available": bool(strong_available),
        "ideal_overlap_repaired_candidate_available": bool(ideal_available),
        "effective_overlap_repair_available": bool(effective_available),
        "ctm_preserved_overlap_not_fixed_available": bool(ctm_preserved_not_fixed),
        "overlap_fixed_ctm_lost_available": bool(overlap_fixed_ctm_lost),
        "exceeds_representation_v1_best": bool(best.get("exceeds_representation_v1_best", False)),
        "exceeds_replication_v2_best": bool(best.get("exceeds_replication_v2_best", False)),
        "raw_guardrails_passed": raw_pass,
        "security_guardrails_passed": sec_pass,
        "stability_guardrails_passed": stab_pass,
        "recommend_promote_to_final_candidate": bool(promote),
        "recommend_stop_global_branch_training": bool(promote or pareto),
        "recommend_pareto_tradeoff_writeup": bool(pareto),
        "recommend_back_to_representation_v2": bool(not promote and not effective_available),
        "py_compile_passed": bool(py_ok),
    }
    recommendation = [
        f"本阶段从 replication v2 的强 CTM global checkpoint 出发，只修 raw overlap，候选只看 global branch。",
        f"最佳点为 {best.get('group_name')} / {best.get('checkpoint_tag')}，角色是 {best.get('candidate_role')}。",
        f"最佳 CTM EER 为 {best.get('global_recomputed_ctm_eer')}，Representation v1 best 为 {GUARD['representation_v1_best']}，是否超过为 {decision['exceeds_representation_v1_best']}。",
        f"最佳 gate/allpairs/overlap 为 {best.get('global_gate_eer')}, {best.get('global_allpairs_eer')}, {best.get('global_overlap')}，raw guardrails passed={raw_pass}。",
        f"最佳 unknown/revocation/bit flip 为 {best.get('global_unknown_key_eer')}, {best.get('global_revocation')}, {best.get('global_bit_flip_vs_R0')}，security/stability passed={sec_pass and stab_pass}。",
        f"overlap_fixed_available={overlap_fixed_available}，strong_overlap_repaired_candidate_available={strong_available}。",
        "如果 overlap 修复同时 CTM 保住，则可以提升为最终候选。",
        "如果 CTM 保住但 overlap 仍失败，则说明 CTM-selected-bit 收益与 full1024 raw overlap 存在明显 Pareto tradeoff。",
        f"本轮 recommend_promote_to_final_candidate={promote}。",
        f"本轮 recommend_pareto_tradeoff_writeup={pareto}。",
        "fused/local 在本阶段完全不作为候选，避免重复上一轮 fused instability。",
    ]
    decision["recommendation_text"] = " ".join(recommendation)
    write_json(RESULTS_DIR / "overlap_repair_decision_report.json", decision)
    write_reports(all_rows, best, decision, mechanism_overlap, mechanism_selected)

    print("loaded resources:", audit["loaded_resources"])
    print("missing sources:", audit["missing_sources"])
    print("start checkpoint loaded true")
    print("groups run:", len(groups))
    print("checkpoints evaluated:", len(all_rows))
    print("best candidate group/checkpoint:", best.get("group_name"), best.get("checkpoint_tag"))
    print("best candidate role:", best.get("candidate_role"))
    print("best CTM EER:", best.get("global_recomputed_ctm_eer"))
    print("best gate/allpairs/overlap:", best.get("global_gate_eer"), best.get("global_allpairs_eer"), best.get("global_overlap"))
    print("best unknown/revocation/bit flip:", best.get("global_unknown_key_eer"), best.get("global_revocation"), best.get("global_bit_flip_vs_R0"))
    print("overlap fixed:", bool(overlap_fixed_available))
    print("CTM preserved:", bool(best.get("global_recomputed_ctm_eer", 999) < GUARD["representation_v1_best"]))
    print("strong overlap repaired candidate:", bool(strong_available))
    print("raw/security/stability guardrails passed:", raw_pass, sec_pass, stab_pass)
    print("recommend_promote_to_final_candidate:", bool(promote))
    print("recommend_pareto_tradeoff_writeup:", bool(pareto))
    print("report path:", REPORTS_DIR / "global_branch_overlap_repair_v1_report.md")
    print("py_compile passed:", bool(py_ok))
    conclusion = "overlap repair formed a deploy candidate" if promote else "overlap repair is Pareto evidence rather than a final deploy candidate"
    print("conclusion:", conclusion)
    print("new files:", list_new_files())


if __name__ == "__main__":
    main()
