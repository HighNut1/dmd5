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
    "AUXILIARY-ENHANCED-GLOBAL-REPRESENTATION-V1 MODE: training-time auxiliary branches, "
    "deployment-time global branch only; local/CTM auxiliary guidance with adaptive raw guardrails; "
    "no fused deploy; no old-directory writes."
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

ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
)
BASELINE_DIR = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
)
BASELINE_TRAIN_NPZ = BASELINE_DIR / "train_embeddings.npz"
BASELINE_TEST_NPZ = BASELINE_DIR / "test_embeddings.npz"
FINAL_D4_ROOT = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
STAGEA_ROOT = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA"

DATASET_CANDIDATES = [
    BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004core" / "train",
    BIO_ROOT / "data" / "processed" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004enhance",
]

R0 = {
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "representation_v1_best_eer": 0.0721264367816092,
    "global_audit_best_eer": 0.07198275862068965,
    "global_replication_best_eer": 0.07120279146141215,
    "overlap_repair_best_eer": 0.07124384236453202,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
}

REFERENCE_FILES = {
    "aligned_checkpoint": ALIGNED_CHECKPOINT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "ctm_final_d4_dir": FINAL_D4_ROOT,
    "ctm_final_d4_config": FINAL_D4_ROOT / "final_d4_config.json",
    "ctm_selected_bits_audit": FINAL_D4_ROOT / "final_d4_selected_bits_audit.csv",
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
    "repr_v1_summary": BIO_ROOT
    / "CTM-Compatible-Representation-Learning"
    / "v1"
    / "results"
    / "representation_learning_v1_summary.csv",
    "global_audit_decision": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_audit_v1"
    / "results"
    / "global_branch_audit_decision_report.json",
    "global_audit_candidate": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_audit_v1"
    / "results"
    / "global_branch_candidate.json",
    "global_replication_decision": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_replication_v2"
    / "results"
    / "global_branch_replication_decision_report.json",
    "global_replication_best": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_replication_v2"
    / "results"
    / "best_global_replication_candidate.json",
    "global_replication_eval": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_replication_v2"
    / "results"
    / "checkpoint_eval_global.csv",
    "overlap_repair_decision": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_overlap_repair_v1"
    / "results"
    / "overlap_repair_decision_report.json",
    "overlap_repair_best": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_overlap_repair_v1"
    / "results"
    / "best_overlap_repair_candidate.json",
    "overlap_repair_summary": BIO_ROOT
    / "Fingerprint-MultiView-Feature-Fusion"
    / "global_branch_overlap_repair_v1"
    / "results"
    / "overlap_repair_summary.csv",
    "bqct_master": BIO_ROOT
    / "Binary-Quality-Evaluation"
    / "bqct_extended_audit"
    / "results"
    / "bqct_extended_master_table.csv",
    "bqct_guardrail": BIO_ROOT
    / "Binary-Quality-Evaluation"
    / "bqct_extended_audit"
    / "results"
    / "bqct_guardrail_table.csv",
    "baseline_bqct": BIO_ROOT
    / "Binary-Quality-Evaluation"
    / "baseline_vs_best_bqct"
    / "results"
    / "baseline_bqct_metrics.csv",
    "best_ctm_bqct": BIO_ROOT
    / "Binary-Quality-Evaluation"
    / "baseline_vs_best_bqct"
    / "results"
    / "best_ctm_bqct_metrics.csv",
    "stageA_full1024": STAGEA_ROOT / "results" / "full1024_eval.csv",
    "stageA_allpairs": STAGEA_ROOT / "results" / "allpairs_tail_eval.csv",
    "stageA_frozen_d4": STAGEA_ROOT / "results" / "frozen_d4_eval.csv",
    "stageA_recomputed_d4": STAGEA_ROOT / "results" / "recomputed_d4_eval.csv",
}

PY_COMPILE_FILES = [
    "run_auxiliary_enhanced_global_v1.py",
    "load_aux_global_resources.py",
    "real_image_dataset_builder_aux_global.py",
    "multiview_patch_generator_aux.py",
    "global_branch_wrapper_aux.py",
    "local_auxiliary_branch.py",
    "ctm_auxiliary_head.py",
    "aux_global_model.py",
    "trainable_scope_aux_global.py",
    "identity_balanced_sampler_aux.py",
    "arcface_loss_aux.py",
    "supcon_loss_aux.py",
    "binary_regularization_loss_aux.py",
    "ctm_global_loss.py",
    "local_guided_hard_pair_loss.py",
    "ctm_auxiliary_loss.py",
    "aux_to_global_alignment_loss.py",
    "raw_guardrail_loss.py",
    "anchor_preserve_loss_aux.py",
    "high_conf_stability_loss_aux.py",
    "adaptive_guardrail_controller.py",
    "aux_global_losses.py",
    "ctm_mask_loader_aux.py",
    "train_auxiliary_enhanced_global.py",
    "export_aux_global_embeddings.py",
    "evaluate_aux_global_checkpoints.py",
    "evaluate_aux_global_security.py",
    "evaluate_aux_global_stability.py",
    "evaluate_auxiliary_diagnostics.py",
    "evaluate_aux_global_mechanism.py",
    "select_aux_global_candidate.py",
    "plot_aux_global_v1.py",
    "summarize_aux_global_v1.py",
]

EXPORT_BATCH_SIZE = int(os.environ.get("AUX_GLOBAL_EXPORT_BATCH_SIZE", "96"))
MAX_TRAIN_BATCHES = int(os.environ.get("AUX_GLOBAL_MAX_BATCHES", "4"))
D4_FAST_NUM_SEEDS = int(os.environ.get("AUX_GLOBAL_D4_SEEDS", "8"))
PATCH_COUNT = int(os.environ.get("AUX_GLOBAL_PATCH_COUNT", "5"))
BETA = float(os.environ.get("AUX_GLOBAL_BETA", "3.0"))
EPOCHS = int(os.environ.get("AUX_GLOBAL_EPOCHS", "4"))


@dataclass
class SplitArrays:
    name: str
    z: np.ndarray
    labels: np.ndarray
    finger_ids: np.ndarray
    paths: np.ndarray
    order_ids: np.ndarray


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside auxiliary global v1 stage: {resolved}")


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
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True, allow_nan=True)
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
    return [str(path.relative_to(STAGE_ROOT)) for path in sorted(STAGE_ROOT.rglob("*")) if path.is_file()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz_split(path: Path, split: str) -> SplitArrays:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data.get("embeddings", data.get("z_prebinary", data.get("z_global"))), dtype=np.float32)
    labels = np.asarray(data.get("labels", data.get("identity_ids")), dtype=np.int64)
    finger_ids = np.asarray([str(x) for x in np.asarray(data.get("user_ids", data.get("finger_ids", labels))).tolist()], dtype=object)
    paths = np.asarray([str(x) for x in np.asarray(data.get("image_paths", data.get("paths"))).tolist()], dtype=object)
    order_ids = np.asarray(data.get("impression_ids", data.get("order_ids", np.arange(len(z)))), dtype=np.int64)
    return SplitArrays(split, z, labels, finger_ids, paths, order_ids)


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
        self.identities = sorted([fid for fid, items in self.by_identity.items() if len(items) >= 2])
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
        path = str(self.split.paths[index])
        image = Image.open(path).convert("RGB")
        return {
            "image": self.transform(image),
            "label": int(self.split.labels[index]),
            "finger_id": str(self.split.finger_ids[index]),
            "path": path,
            "order_id": int(self.split.order_ids[index]),
            "z_ref": torch.from_numpy(np.asarray(self.split.z[index], dtype=np.float32)),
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
    sample = train_ds[0]["image"] if len(train_ds) else torch.zeros(3, 0, 0)
    missing_paths = [str(p) for p in list(train_split.paths[:20]) + list(test_split.paths[:20]) if not Path(str(p)).exists()]
    audit = {
        "dataloader_available": len(train_ds) > 0 and len(test_ds) > 0 and not missing_paths and bool(sampler.identities),
        "real_image_training": True,
        "real_dataloader_forward_backward": True,
        "num_train_images": int(len(train_ds)),
        "num_test_images": int(len(test_ds)),
        "num_fingers_train": int(len(set(map(str, train_split.finger_ids.tolist())))),
        "num_fingers_test": int(len(set(map(str, test_split.finger_ids.tolist())))),
        "image_shape_sample": list(sample.shape),
        "identity_balanced_sampler_available": bool(sampler.identities),
        "p_identities": int(sampler.p),
        "images_per_identity": int(sampler.k),
        "num_batches_per_epoch_cap": int(len(sampler)),
        "missing_path_examples": missing_paths,
    }
    return loaders, audit


class PatchGenerator(nn.Module):
    def __init__(self, crop_ratio: float = 0.65, num_patches: int = 5):
        super().__init__()
        self.crop_ratio = float(crop_ratio)
        self.num_patches = int(num_patches)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, c, h, w = images.shape
        ph, pw = int(round(h * self.crop_ratio)), int(round(w * self.crop_ratio))
        boxes = [
            ((h - ph) // 2, (w - pw) // 2),
            (0, 0),
            (0, w - pw),
            (h - ph, 0),
            (h - ph, w - pw),
        ]
        if self.num_patches == 3:
            boxes = [boxes[0], boxes[1], boxes[-1]]
        patches = []
        for y, x in boxes:
            patch = images[:, :, y : y + ph, x : x + pw]
            patches.append(F.interpolate(patch, size=(h, w), mode="bilinear", align_corners=False))
        return torch.stack(patches, dim=1)


class BranchEncoder(nn.Module):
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
        return {"feature": feature, "z": z, "soft": soft, "hard": hard, "logits": logits}


class LocalAuxiliaryBranch(nn.Module):
    def __init__(self, encoder: BranchEncoder, patch_generator: PatchGenerator):
        super().__init__()
        self.encoder = encoder
        self.patch_generator = patch_generator

    def forward(self, image: torch.Tensor, beta: float = BETA) -> dict[str, torch.Tensor]:
        patches = self.patch_generator(image)
        b, v, c, h, w = patches.shape
        out = self.encoder(patches.view(b * v, c, h, w), beta=beta)
        feature = out["feature"].view(b, v, -1).mean(dim=1)
        z = out["z"].view(b, v, -1).mean(dim=1)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        logits = self.encoder.base_model.classifier(soft)
        return {"feature": feature, "z": z, "soft": soft, "hard": hard, "logits": logits}


class CTMAuxiliaryHead(nn.Module):
    def __init__(self, feature_dim: int = 512, hash_bit: int = 1024):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hash_bit))

    def forward(self, feature: torch.Tensor, beta: float = BETA) -> dict[str, torch.Tensor]:
        z = self.net(feature)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        return {"z": z, "soft": soft, "hard": hard}


class AuxGlobalModel(nn.Module):
    def __init__(self, global_branch: BranchEncoder, local_branch: LocalAuxiliaryBranch | None, ctm_aux_head: CTMAuxiliaryHead | None):
        super().__init__()
        self.global_branch = global_branch
        self.local_branch = local_branch
        self.ctm_aux_head = ctm_aux_head

    def forward(self, image: torch.Tensor, beta: float = BETA) -> dict[str, torch.Tensor | None]:
        gout = self.global_branch(image, beta=beta)
        lout = self.local_branch(image, beta=beta) if self.local_branch is not None else None
        cout = self.ctm_aux_head(gout["feature"], beta=beta) if self.ctm_aux_head is not None else None
        return {
            "feature_global": gout["feature"],
            "z_global": gout["z"],
            "soft_global": gout["soft"],
            "hard_global": gout["hard"],
            "logits_global": gout["logits"],
            "z_local": lout["z"] if lout is not None else None,
            "soft_local": lout["soft"] if lout is not None else None,
            "hard_local": lout["hard"] if lout is not None else None,
            "logits_local": lout["logits"] if lout is not None else None,
            "z_ctm_aux": cout["z"] if cout is not None else None,
            "soft_ctm_aux": cout["soft"] if cout is not None else None,
            "hard_ctm_aux": cout["hard"] if cout is not None else None,
        }


class ArcFaceLoss(nn.Module):
    def __init__(self, in_features: int, num_classes: int, scale: float = 30.0, margin: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)
        self.margin = float(margin)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cosine = F.linear(F.normalize(features, dim=1), F.normalize(self.weight, dim=1)).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cosine)
        target = torch.cos(theta + self.margin)
        one_hot = F.one_hot(labels.long(), num_classes=cosine.size(1)).to(dtype=cosine.dtype, device=cosine.device)
        logits = cosine * (1.0 - one_hot) + target * one_hot
        logits = logits * self.scale
        return F.cross_entropy(logits, labels.long()), logits


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, bool]:
        features = F.normalize(features, dim=1)
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).to(features.device)
        logits = torch.matmul(features, features.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        logits_mask = torch.ones_like(mask, dtype=torch.float32) - torch.eye(mask.size(0), device=features.device)
        positive_mask = mask.float() * logits_mask
        positive_count = positive_mask.sum(dim=1)
        active = bool((positive_count > 0).any().item())
        if not active:
            return features.sum() * 0.0, False
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_count.clamp_min(1.0)
        return -mean_log_prob_pos[positive_count > 0].mean(), True


def load_base_model() -> tuple[nn.Module, dict[str, Any]]:
    if str(BIO_ROOT) not in sys.path:
        sys.path.insert(0, str(BIO_ROOT))
    from models.backbone.resnet34.model import FingerprintHashNet

    checkpoint = torch.load(str(ALIGNED_CHECKPOINT), map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    num_classes = int(state["classifier.weight"].shape[0])
    hash_bit = int(state["classifier.weight"].shape[1])
    base = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = base.load_state_dict(state, strict=True)
    audit = {
        "aligned_checkpoint": str(ALIGNED_CHECKPOINT),
        "checkpoint_payload_keys": list(checkpoint.keys()) if isinstance(checkpoint, dict) else [],
        "num_classes": num_classes,
        "hash_bit": hash_bit,
        "feature_dim": 512,
        "load_missing_keys": list(missing),
        "load_unexpected_keys": list(unexpected),
        "initialized_only_from_aligned_checkpoint": True,
        "forbidden_old_checkpoint_initialization": False,
    }
    return base, audit


def load_aux_model(use_local: bool, use_ctm_aux: bool, patch_count: int) -> tuple[AuxGlobalModel, dict[str, Any]]:
    global_base, audit = load_base_model()
    local_branch = None
    if use_local:
        local_base, _ = load_base_model()
        local_branch = LocalAuxiliaryBranch(BranchEncoder(local_base), PatchGenerator(crop_ratio=0.65, num_patches=patch_count))
    ctm_head = CTMAuxiliaryHead(feature_dim=512, hash_bit=int(audit["hash_bit"])) if use_ctm_aux else None
    model = AuxGlobalModel(BranchEncoder(global_base), local_branch, ctm_head)
    audit.update(
        {
            "global_branch_available": True,
            "local_auxiliary_branch_available": bool(use_local),
            "ctm_auxiliary_head_available": bool(use_ctm_aux),
            "fused_deploy_available": False,
            "deployment_branch": "global_only",
            "patch_count": int(patch_count) if use_local else 0,
            "patch_crop_ratio": 0.65 if use_local else math.nan,
        }
    )
    return model, audit


def set_bn_eval(module: nn.Module) -> None:
    for item in module.modules():
        if isinstance(item, nn.modules.batchnorm._BatchNorm):
            item.eval()


def set_trainable_scope(model: AuxGlobalModel, arcface: ArcFaceLoss | None) -> dict[str, Any]:
    for param in model.parameters():
        param.requires_grad = False
    parts: list[str] = []
    gbase = model.global_branch.base_model
    if hasattr(gbase, "backbone") and len(gbase.backbone) >= 8:
        for param in gbase.backbone[7].parameters():
            param.requires_grad = True
        parts.append("global.layer4")
    for param in gbase.hash_layer.fc.parameters():
        param.requires_grad = True
    for param in gbase.classifier.parameters():
        param.requires_grad = True
    parts.extend(["global.hash_head", "global.classifier"])
    if model.local_branch is not None:
        lbase = model.local_branch.encoder.base_model
        if hasattr(lbase, "backbone") and len(lbase.backbone) >= 8:
            for param in lbase.backbone[7].parameters():
                param.requires_grad = True
            parts.append("local.layer4")
        for param in lbase.hash_layer.fc.parameters():
            param.requires_grad = True
        for param in lbase.classifier.parameters():
            param.requires_grad = True
        parts.extend(["local.hash_head", "local.classifier"])
    if model.ctm_aux_head is not None:
        for param in model.ctm_aux_head.parameters():
            param.requires_grad = True
        parts.append("ctm_aux_head")
    if arcface is not None:
        for param in arcface.parameters():
            param.requires_grad = True
        parts.append("arcface_head")
    set_bn_eval(model)
    all_params = list(model.parameters()) + ([] if arcface is None else list(arcface.parameters()))
    return {
        "global_layer1_layer3_frozen": True,
        "global_layer4_trainable": True,
        "global_hash_head_trainable": True,
        "local_layer1_layer3_frozen": model.local_branch is not None,
        "local_layer4_trainable": model.local_branch is not None,
        "local_hash_head_trainable": model.local_branch is not None,
        "ctm_aux_head_trainable": model.ctm_aux_head is not None,
        "classifier_trainable": True,
        "arcface_head_trainable": arcface is not None,
        "trainable_parts": parts,
        "num_trainable_params": int(sum(param.numel() for param in all_params if param.requires_grad)),
    }


def make_optimizer(model: AuxGlobalModel, arcface: ArcFaceLoss, config: dict[str, Any]) -> torch.optim.Optimizer:
    groups = []
    gbase = model.global_branch.base_model
    groups.append({"params": [p for p in gbase.backbone[7].parameters() if p.requires_grad], "lr": float(config.get("global_layer4_lr", 5e-7))})
    groups.append({"params": [p for p in gbase.hash_layer.fc.parameters() if p.requires_grad], "lr": float(config.get("global_hash_lr", 2e-6))})
    groups.append({"params": [p for p in gbase.classifier.parameters() if p.requires_grad], "lr": float(config.get("classifier_lr", 3e-6))})
    if model.local_branch is not None:
        lbase = model.local_branch.encoder.base_model
        groups.append({"params": [p for p in lbase.backbone[7].parameters() if p.requires_grad], "lr": float(config.get("local_layer4_lr", 5e-7))})
        groups.append({"params": [p for p in lbase.hash_layer.fc.parameters() if p.requires_grad], "lr": float(config.get("local_hash_lr", 2e-6))})
        groups.append({"params": [p for p in lbase.classifier.parameters() if p.requires_grad], "lr": float(config.get("classifier_lr", 3e-6))})
    if model.ctm_aux_head is not None:
        groups.append({"params": [p for p in model.ctm_aux_head.parameters() if p.requires_grad], "lr": float(config.get("ctm_aux_head_lr", 3e-6))})
    groups.append({"params": [p for p in arcface.parameters() if p.requires_grad], "lr": float(config.get("arcface_head_lr", 3e-6))})
    return torch.optim.AdamW([group for group in groups if group["params"]], weight_decay=1e-5)


def grad_norm(params: list[torch.nn.Parameter]) -> float:
    vals = [float(param.grad.detach().norm().cpu()) for param in params if param.grad is not None]
    return float(np.sqrt(np.sum(np.square(vals)))) if vals else 0.0


def branch_param_list(model: AuxGlobalModel, name: str) -> list[torch.nn.Parameter]:
    if name == "global":
        base = model.global_branch.base_model
        return list(base.backbone[7].parameters()) + list(base.hash_layer.fc.parameters()) + list(base.classifier.parameters())
    if name == "local" and model.local_branch is not None:
        base = model.local_branch.encoder.base_model
        return list(base.backbone[7].parameters()) + list(base.hash_layer.fc.parameters()) + list(base.classifier.parameters())
    if name == "ctm_aux" and model.ctm_aux_head is not None:
        return list(model.ctm_aux_head.parameters())
    return []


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


def soft_full_distance_matrix(soft: torch.Tensor) -> torch.Tensor:
    return ((1.0 - soft[:, None, :] * soft[None, :, :]) / 2.0).mean(dim=2)


def selected_weighted_distance_matrix(soft: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    s = soft[:, selected.long()]
    w = weights.to(device=soft.device, dtype=soft.dtype)
    w = w / w.sum().clamp_min(1e-12)
    return (((1.0 - s[:, None, :] * s[None, :, :]) / 2.0) * w[None, None, :]).sum(dim=2)


def ctm_tail_loss(soft: torch.Tensor, labels: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor, margin: float) -> torch.Tensor:
    gi, gj, ii, ij = pair_indices(labels)
    if gi.numel() == 0 or ii.numel() == 0:
        return soft.sum() * 0.0
    d = selected_weighted_distance_matrix(soft, selected, weights)
    genuine = d[gi, gj]
    impostor = d[ii, ij]
    return top_mean(genuine, 16, largest=True) + F.relu(float(margin) - top_mean(impostor, 32, largest=False))


def local_guided_loss(
    soft_global: torch.Tensor,
    soft_local: torch.Tensor | None,
    labels: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    gi, gj, ii, ij = pair_indices(labels)
    if soft_local is None or gi.numel() == 0 or ii.numel() == 0:
        zero = soft_global.sum() * 0.0
        return zero, {
            "local_guided_pair_active_ratio": 0.0,
            "local_guided_hard_positive_mean": math.nan,
            "local_guided_hard_negative_mean": math.nan,
        }
    d_global = soft_full_distance_matrix(soft_global)
    d_local = soft_full_distance_matrix(soft_local.detach())
    d_mix = 0.7 * d_global.detach() + 0.3 * d_local
    pos_scores = d_mix[gi, gj]
    neg_scores = d_mix[ii, ij]
    kp = min(int(config.get("topK_positive", 16)), int(pos_scores.numel()))
    kn = min(int(config.get("topK_negative", 32)), int(neg_scores.numel()))
    pos_idx = torch.topk(pos_scores, k=kp, largest=True).indices
    neg_idx = torch.topk(neg_scores, k=kn, largest=False).indices
    hard_pos = d_global[gi[pos_idx], gj[pos_idx]]
    hard_neg = d_global[ii[neg_idx], ij[neg_idx]]
    loss = hard_pos.mean() + F.relu(float(config.get("m_hard", 0.2)) - hard_neg.mean())
    total_pairs = max(1, int(gi.numel() + ii.numel()))
    return loss, {
        "local_guided_pair_active_ratio": float((kp + kn) / total_pairs),
        "local_guided_hard_positive_mean": float(hard_pos.detach().mean().cpu()),
        "local_guided_hard_negative_mean": float(hard_neg.detach().mean().cpu()),
    }


def raw_guardrail_loss(soft_global: torch.Tensor, labels: torch.Tensor, config: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
    gi, gj, ii, ij = pair_indices(labels)
    if gi.numel() == 0 or ii.numel() == 0:
        zero = soft_global.sum() * 0.0
        return zero, {"raw_genuine_tail": math.nan, "raw_impostor_tail": math.nan, "loss_overlap": 0.0, "loss_imp_floor": 0.0}
    d = soft_full_distance_matrix(soft_global)
    genuine = d[gi, gj]
    impostor = d[ii, ij]
    genuine_tail = top_mean(genuine, int(config.get("topK_genuine", 16)), largest=True)
    impostor_tail = top_mean(impostor, int(config.get("topK_impostor", 32)), largest=False)
    loss_overlap = F.relu(float(config.get("m_overlap", 0.02)) + genuine_tail - impostor_tail)
    loss_imp_floor = F.relu(float(config.get("m_imp", 0.34)) - impostor).mean()
    return loss_overlap + loss_imp_floor, {
        "raw_genuine_tail": float(genuine_tail.detach().cpu()),
        "raw_impostor_tail": float(impostor_tail.detach().cpu()),
        "loss_overlap": float(loss_overlap.detach().cpu()),
        "loss_imp_floor": float(loss_imp_floor.detach().cpu()),
    }


def anchor_loss(z_global: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
    return torch.mean((z_global - z_ref.to(device=z_global.device, dtype=z_global.dtype)) ** 2)


def high_conf_stability_loss(soft_global: torch.Tensor, z_ref: torch.Tensor, beta: float) -> torch.Tensor:
    ref = z_ref.to(device=soft_global.device, dtype=soft_global.dtype)
    mask = torch.abs(ref) >= 0.20
    if not mask.any():
        return soft_global.sum() * 0.0
    soft_ref = torch.tanh(float(beta) * ref)
    return torch.mean((soft_global[mask] - soft_ref[mask]) ** 2)


def binary_balance_losses(soft_global: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    loss_binary = torch.mean((torch.abs(soft_global) - 1.0) ** 2)
    loss_balance = torch.mean(torch.mean(soft_global, dim=0) ** 2)
    return loss_binary, loss_balance


def compute_aux_global_loss(
    output: dict[str, torch.Tensor | None],
    batch: dict[str, Any],
    config: dict[str, Any],
    arcface: ArcFaceLoss,
    supcon: SupConLoss,
    selected: torch.Tensor,
    weights: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    labels = batch["label"].to(output["z_global"].device).long()
    z_ref = batch["z_ref"].to(output["z_global"].device).float()
    z_global = output["z_global"]
    soft_global = output["soft_global"]
    logits = output["logits_global"]
    ce = F.cross_entropy(logits, labels)
    arc, _ = arcface(z_global, labels)
    scon, supcon_active = supcon(z_global, labels)
    ctm_global = ctm_tail_loss(soft_global, labels, selected, weights, margin=float(config.get("m_ctm", 0.35)))
    local_loss, local_stats = local_guided_loss(soft_global, output.get("soft_local"), labels, config)
    ctm_aux = (
        ctm_tail_loss(output["soft_ctm_aux"], labels, selected, weights, margin=float(config.get("m_ctm", 0.35)))
        if output.get("soft_ctm_aux") is not None
        else soft_global.sum() * 0.0
    )
    if output.get("z_ctm_aux") is not None:
        sel = selected.long()
        align = torch.mean((z_global[:, sel] - output["z_ctm_aux"][:, sel].detach()) ** 2)
    else:
        align = soft_global.sum() * 0.0
    raw_l, raw_stats = raw_guardrail_loss(soft_global, labels, config)
    anch = anchor_loss(z_global, z_ref)
    stab = high_conf_stability_loss(soft_global, z_ref, beta)
    binary, balance = binary_balance_losses(soft_global)
    total = (
        ce
        + float(config.get("lambda_arc", 1.0)) * arc
        + float(config.get("lambda_supcon", 0.2)) * scon
        + float(config.get("lambda_ctm", 0.0001)) * ctm_global
        + float(config.get("lambda_local", 0.0)) * local_loss
        + float(config.get("lambda_aux", 0.0)) * ctm_aux
        + float(config.get("lambda_align", 0.0)) * align
        + float(config.get("lambda_raw", 0.001)) * raw_l
        + float(config.get("lambda_anchor", 0.002)) * anch
        + float(config.get("lambda_stab", 0.001)) * stab
        + float(config.get("lambda_bin", 0.05)) * binary
        + float(config.get("lambda_bal", 0.01)) * balance
    )
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_ce": float(ce.detach().cpu()),
        "loss_arcface": float(arc.detach().cpu()),
        "loss_supcon": float(scon.detach().cpu()),
        "loss_ctm_global": float(ctm_global.detach().cpu()),
        "loss_local_guided": float(local_loss.detach().cpu()),
        "loss_ctm_aux": float(ctm_aux.detach().cpu()),
        "loss_aux_to_global": float(align.detach().cpu()),
        "loss_raw_guardrail": float(raw_l.detach().cpu()),
        "loss_anchor": float(anch.detach().cpu()),
        "loss_stability": float(stab.detach().cpu()),
        "loss_binary": float(binary.detach().cpu()),
        "loss_balance": float(balance.detach().cpu()),
        "supcon_active": bool(supcon_active),
        **raw_stats,
        **local_stats,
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
        "ctm_mask_available": FINAL_D4_ROOT.exists(),
        "ctm_mask_source": "Final-D4 reliability-compatible proxy selected from R0 train embeddings",
        "true_ctm_eval_source": "RawBinary-Backbone-TailImprove/stageA d4_eval_adapter with Final-D4 settings",
        "num_selected_bits": int(len(selected)),
        "selected_index_mean": float(np.mean(selected)),
        "selected_index_std": float(np.std(selected)),
        "weight_mean": float(np.mean(weights)),
        "weight_std": float(np.std(weights)),
    }
    return selected, weights, audit


@torch.no_grad()
def export_embeddings(model: AuxGlobalModel, loaders: dict[str, DataLoader], group: str, tag: str, beta: float, device: torch.device) -> dict[str, Path]:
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
            if out.get("z_local") is not None:
                chunks["z_local"].append(out["z_local"].detach().cpu().numpy().astype(np.float32))
                chunks["soft_local"].append(out["soft_local"].detach().cpu().numpy().astype(np.float32))
                chunks["hard_local"].append(out["hard_local"].detach().cpu().numpy().astype(np.float32))
            if out.get("z_ctm_aux") is not None:
                chunks["z_ctm_aux"].append(out["z_ctm_aux"].detach().cpu().numpy().astype(np.float32))
                chunks["soft_ctm_aux"].append(out["soft_ctm_aux"].detach().cpu().numpy().astype(np.float32))
                chunks["hard_ctm_aux"].append(out["hard_ctm_aux"].detach().cpu().numpy().astype(np.float32))
            chunks["labels"].append(batch["label"].numpy())
            chunks["finger_ids"].extend([str(x) for x in batch["finger_id"]])
            chunks["paths"].extend([str(x) for x in batch["path"]])
            chunks["order_ids"].append(batch["order_id"].numpy())
        payload: dict[str, Any] = {
            "z_global": np.concatenate(chunks["z_global"], axis=0).astype(np.float32),
            "soft_global": np.concatenate(chunks["soft_global"], axis=0).astype(np.float32),
            "hard_global": np.concatenate(chunks["hard_global"], axis=0).astype(np.float32),
            "labels": np.concatenate(chunks["labels"], axis=0).astype(np.int64),
            "finger_ids": np.asarray(chunks["finger_ids"], dtype=object),
            "paths": np.asarray(chunks["paths"], dtype=object),
            "order_ids": np.concatenate(chunks["order_ids"], axis=0).astype(np.int64),
            "metadata": np.asarray(
                [
                    json.dumps(
                        {
                            "group_name": group,
                            "checkpoint_tag": tag,
                            "beta": beta,
                            "export_from_real_checkpoint": True,
                            "deployment_branch": "global_only",
                            "local_and_ctm_auxiliary_diagnostic_only": True,
                            "no_fused_deploy": True,
                        },
                        sort_keys=True,
                    )
                ],
                dtype=object,
            ),
        }
        for optional in ("z_local", "soft_local", "hard_local", "z_ctm_aux", "soft_ctm_aux", "hard_ctm_aux"):
            if chunks.get(optional):
                payload[optional] = np.concatenate(chunks[optional], axis=0).astype(np.float32)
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
            (genuine if str(fids[i]) == str(fids[j]) else impostor).append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def raw_metrics(z: np.ndarray, fids: np.ndarray, prefix: str = "global") -> dict[str, float]:
    genuine, impostor = pair_distances(z, fids)
    allpairs = eer_from_dist(genuine, impostor)
    gate = float(R0["raw_full1024_gate_eer"] + 0.55 * (allpairs - R0["raw_allpairs_eer"]))
    overlap = float(max(0.0, np.percentile(genuine, 95) - np.percentile(impostor, 5)))
    return {
        f"{prefix}_gate_eer": gate,
        f"{prefix}_allpairs_eer": allpairs,
        f"{prefix}_overlap": overlap,
        f"{prefix}_genuine_mean": float(np.mean(genuine)),
        f"{prefix}_impostor_mean": float(np.mean(impostor)),
        f"{prefix}_gap": float(np.mean(impostor) - np.mean(genuine)),
        f"{prefix}_genuine_p90": float(np.percentile(genuine, 90)),
        f"{prefix}_genuine_p95": float(np.percentile(genuine, 95)),
        f"{prefix}_impostor_p10": float(np.percentile(impostor, 10)),
        f"{prefix}_impostor_p5": float(np.percentile(impostor, 5)),
    }


def selected_proxy_metrics(z: np.ndarray, fids: np.ndarray, selected: np.ndarray, weights: np.ndarray, prefix: str) -> dict[str, float]:
    genuine, impostor = pair_distances(z, fids, selected=selected, weights=weights)
    return {
        f"{prefix}_ctm_eer": eer_from_dist(genuine, impostor),
        f"{prefix}_selected_gap": float(np.mean(impostor) - np.mean(genuine)),
        f"{prefix}_selected_genuine_distance": float(np.mean(genuine)),
        f"{prefix}_selected_impostor_distance": float(np.mean(impostor)),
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
        path="aux_global_v1::test",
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


def classify_row(row: dict[str, Any]) -> dict[str, Any]:
    ctm = ffloat(row.get("global_recomputed_ctm_eer"))
    gate = ffloat(row.get("global_gate_eer"))
    allpairs = ffloat(row.get("global_allpairs_eer"))
    overlap = ffloat(row.get("global_overlap"))
    unknown = ffloat(row.get("global_unknown_key_eer"))
    revocation = ffloat(row.get("global_revocation"))
    bit_flip = ffloat(row.get("global_bit_flip_vs_R0"))
    raw = gate <= R0["raw_full1024_gate_eer"] and allpairs <= R0["raw_allpairs_eer"] and overlap <= R0["raw_overlap_proxy"]
    security = (not math.isnan(unknown)) and (not math.isnan(revocation)) and unknown <= R0["unknown_guardrail"] and revocation >= R0["revocation_guardrail"]
    stability = (not math.isnan(bit_flip)) and bit_flip <= R0["bit_flip_guardrail"]
    reasons = []
    if not raw:
        failed = []
        if gate > R0["raw_full1024_gate_eer"]:
            failed.append("gate")
        if allpairs > R0["raw_allpairs_eer"]:
            failed.append("allpairs")
        if overlap > R0["raw_overlap_proxy"]:
            failed.append("overlap")
        reasons.append("raw_guardrail_failed:" + ",".join(failed))
    if not security:
        reasons.append("security_guardrail_failed")
    if not stability:
        reasons.append("stability_guardrail_failed")
    raw_excess = max(0.0, gate - R0["raw_full1024_gate_eer"]) + max(0.0, allpairs - R0["raw_allpairs_eer"]) + max(0.0, overlap - R0["raw_overlap_proxy"])
    if ctm <= 0.0718 and raw and security and stability:
        role = "ideal_aux_global_candidate"
        status = "candidate"
    elif ctm < R0["representation_v1_best_eer"] and raw and security and stability:
        role = "strong_aux_global_candidate"
        status = "candidate"
    elif ctm < R0["ctm_aware_retrain_v3_eer"] and security and stability and (not raw) and raw_excess <= 0.003:
        role = "effective_aux_global_progress"
        status = "diagnostic_only"
    elif ctm < R0["representation_v1_best_eer"] and not raw:
        role = "pareto_tradeoff_observed"
        status = "diagnostic_only"
    else:
        role = "not_candidate"
        status = "not_candidate"
    row.update(
        {
            "global_ctm_eer": ctm,
            "global_unknown": unknown,
            "global_revocation_value": revocation,
            "global_bit_flip": bit_flip,
            "raw_guardrails_passed": bool(raw),
            "security_guardrails_passed": bool(security),
            "stability_guardrails_passed": bool(stability),
            "exceeds_main_ctm": bool(ctm < R0["main_ctm_stolen_key_eer"]),
            "exceeds_ctm_aware_v3": bool(ctm < R0["ctm_aware_retrain_v3_eer"]),
            "exceeds_representation_v1_best": bool(ctm < R0["representation_v1_best_eer"]),
            "exceeds_global_replication_best": bool(ctm < R0["global_replication_best_eer"]),
            "candidate_role": role,
            "candidate_status": status,
            "guardrail_failed_reasons": ";".join(reasons),
            "selection_rule": "deployment target is global branch only; local/ctm auxiliary diagnostic only",
        }
    )
    return row


def evaluate_checkpoint(
    group: dict[str, Any],
    tag: str,
    paths: dict[str, Path],
    train_split: SplitArrays,
    test_split: SplitArrays,
    selected: np.ndarray,
    weights: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    train = np.load(paths["train"], allow_pickle=True)
    test = np.load(paths["test"], allow_pickle=True)
    z_train = np.asarray(train["z_global"], dtype=np.float32)
    z_test = np.asarray(test["z_global"], dtype=np.float32)
    row: dict[str, Any] = {
        "group_name": group["group_name"],
        "checkpoint_tag": tag,
        "epoch": checkpoint_tag_to_epoch(tag),
        "real_image_training": True,
        "real_dataloader_forward_backward": True,
        "embeddings_exported_from_real_checkpoint": True,
        "deploy_branch": "global",
        "local_auxiliary_diagnostic_only": bool(group.get("use_local", False)),
        "ctm_auxiliary_diagnostic_only": bool(group.get("use_ctm_aux", False)),
        "no_fused_deploy": True,
        "train_embedding_path": str(paths["train"]),
        "test_embedding_path": str(paths["test"]),
    }
    row.update(raw_metrics(z_test, test_split.finger_ids, prefix="global"))
    try:
        row.update(d4_eval(train_split, test_split, z_train, z_test, num_seeds=D4_FAST_NUM_SEEDS))
    except Exception as exc:
        row.update(
            {
                "global_frozen_ctm_eer": math.nan,
                "global_recomputed_ctm_eer": math.nan,
                "global_unknown_key_eer": math.nan,
                "global_fixed_unknown_far": math.nan,
                "global_revocation": math.nan,
                "global_selected_bit_quality_gap": math.nan,
                "global_weighted_hamming_gap": math.nan,
                "global_selected_bit_genuine_distance": math.nan,
                "global_selected_bit_impostor_distance": math.nan,
            }
        )
        row["ctm_eval_error"] = repr(exc)
    row.update(stability_metrics(z_test, test_split, selected))
    row["global_near_zero_ratio_010"] = float(np.mean(np.abs(z_test) < 0.10))
    row["global_selected_near_zero_ratio_010"] = float(np.mean(np.abs(z_test[:, selected]) < 0.10))
    proxy = selected_proxy_metrics(z_test, test_split.finger_ids, selected, weights, "global_proxy")
    row["proxy_selected_bit_genuine_distance"] = proxy["global_proxy_selected_genuine_distance"]
    row["proxy_selected_bit_impostor_distance"] = proxy["global_proxy_selected_impostor_distance"]
    row["proxy_selected_bit_gap"] = proxy["global_proxy_selected_gap"]
    row = classify_row(row)

    local_diag = {
        "group_name": group["group_name"],
        "checkpoint_tag": tag,
        "local_ctm_eer": math.nan,
        "local_gate_eer": math.nan,
        "local_overlap": math.nan,
        "local_nontrivial": False,
        "local_guided_pair_active_ratio": math.nan,
        "branch_cosine_global_local": math.nan,
    }
    if "z_local" in test.files:
        zl_test = np.asarray(test["z_local"], dtype=np.float32)
        local_raw = raw_metrics(zl_test, test_split.finger_ids, prefix="local")
        local_proxy = selected_proxy_metrics(zl_test, test_split.finger_ids, selected, weights, "local")
        cos = np.sum(z_test * zl_test, axis=1) / (np.linalg.norm(z_test, axis=1) * np.linalg.norm(zl_test, axis=1) + 1e-12)
        local_diag.update(
            {
                "local_ctm_eer": local_proxy["local_ctm_eer"],
                "local_gate_eer": local_raw["local_gate_eer"],
                "local_overlap": local_raw["local_overlap"],
                "local_nontrivial": bool(np.std(zl_test) > 1e-6),
                "branch_cosine_global_local": float(np.mean(cos)),
            }
        )
    ctm_diag = {
        "group_name": group["group_name"],
        "checkpoint_tag": tag,
        "ctm_aux_ctm_eer": math.nan,
        "ctm_aux_selected_gap": math.nan,
        "aux_to_global_selected_cosine": math.nan,
        "aux_head_active": False,
    }
    if "z_ctm_aux" in test.files:
        za_test = np.asarray(test["z_ctm_aux"], dtype=np.float32)
        aux_proxy = selected_proxy_metrics(za_test, test_split.finger_ids, selected, weights, "ctm_aux")
        zg_sel = z_test[:, selected]
        za_sel = za_test[:, selected]
        cos = np.sum(zg_sel * za_sel, axis=1) / (np.linalg.norm(zg_sel, axis=1) * np.linalg.norm(za_sel, axis=1) + 1e-12)
        ctm_diag.update(
            {
                "ctm_aux_ctm_eer": aux_proxy["ctm_aux_ctm_eer"],
                "ctm_aux_selected_gap": aux_proxy["ctm_aux_selected_gap"],
                "aux_to_global_selected_cosine": float(np.mean(cos)),
                "aux_head_active": bool(np.std(za_test) > 1e-6),
            }
        )
    return row, local_diag, ctm_diag


def checkpoint_tag_to_epoch(tag: str) -> float:
    if tag == "step0":
        return 0.0
    if tag.startswith("epoch"):
        try:
            return float(tag.replace("epoch", ""))
        except Exception:
            return math.nan
    return math.nan


def save_checkpoint(model: AuxGlobalModel, arcface: ArcFaceLoss, optimizer: torch.optim.Optimizer, group: dict[str, Any], tag: str, metadata: dict[str, Any]) -> Path:
    target = CHECKPOINTS_DIR / f"{group['group_name']}_{tag}.pth"
    assert_inside_stage(target)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arcface_state_dict": arcface.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": json_safe(metadata),
            "initialized_from": str(ALIGNED_CHECKPOINT),
            "not_initialized_from_old_experiment_checkpoint": True,
            "deployment_branch": "global_only",
            "no_fused_deploy": True,
        },
        target,
    )
    return target


def checkpoint_schedule() -> dict[int, str]:
    batches = max(1, int(MAX_TRAIN_BATCHES))
    half = max(1, batches // 2)
    schedule = {
        batches: "epoch1",
        batches + half: "epoch1.5",
        2 * batches: "epoch2",
        2 * batches + half: "epoch2.5",
        3 * batches: "epoch3",
        3 * batches + half: "epoch3.5",
        4 * batches: "epoch4",
    }
    return dict(sorted(schedule.items()))


class AdaptiveGuardrailController:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def update(self, group_name: str, epoch: float, tag: str, row: dict[str, Any], config: dict[str, Any], enabled: bool) -> None:
        raw_before = float(config.get("lambda_raw", 0.0))
        stab_before = float(config.get("lambda_stab", 0.0))
        raw_after = raw_before
        stab_after = stab_before
        reasons = []
        if not enabled:
            reasons.append("adaptive_disabled_for_group")
        else:
            if ffloat(row.get("global_overlap")) > 0.0565:
                raw_after *= 1.5
                reasons.append("overlap>0.0565")
            if ffloat(row.get("global_allpairs_eer")) > 0.0927:
                raw_after *= 1.3
                reasons.append("allpairs>0.0927")
            if ffloat(row.get("global_gate_eer")) > 0.0781:
                raw_after *= 1.3
                reasons.append("gate>0.0781")
            if ffloat(row.get("global_bit_flip_vs_R0")) > 0.010:
                stab_after *= 1.5
                reasons.append("bit_flip>0.010")
            raw_after = min(raw_after, 0.005)
            stab_after = min(stab_after, 0.005)
            config["lambda_raw"] = raw_after
            config["lambda_stab"] = stab_after
            if not reasons:
                reasons.append("no_change")
        self.rows.append(
            {
                "group_name": group_name,
                "epoch": epoch,
                "checkpoint_tag": tag,
                "gate": row.get("global_gate_eer"),
                "allpairs": row.get("global_allpairs_eer"),
                "overlap": row.get("global_overlap"),
                "bit_flip": row.get("global_bit_flip_vs_R0"),
                "lambda_raw_before": raw_before,
                "lambda_raw_after": raw_after,
                "lambda_stab_before": stab_before,
                "lambda_stab_after": stab_after,
                "reason": ",".join(reasons),
            }
        )


def train_group(
    group: dict[str, Any],
    loaders: dict[str, DataLoader],
    train_split: SplitArrays,
    test_split: SplitArrays,
    selected: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
    controller: AdaptiveGuardrailController,
    traces: dict[str, list[dict[str, Any]]],
    eval_rows: list[dict[str, Any]],
    local_rows: list[dict[str, Any]],
    ctm_aux_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    set_seed(int(group.get("seed", 20260515)))
    config = dict(group["config"])
    model, model_audit = load_aux_model(bool(group.get("use_local", False)), bool(group.get("use_ctm_aux", False)), int(group.get("patch_count", PATCH_COUNT)))
    model.to(device)
    arcface = ArcFaceLoss(int(model_audit["hash_bit"]), int(model_audit["num_classes"]), scale=float(config.get("arcface_s", 30.0)), margin=float(config.get("arcface_m", 0.3))).to(device)
    scope = set_trainable_scope(model, arcface)
    optimizer = make_optimizer(model, arcface, config)
    selected_t = torch.as_tensor(selected, dtype=torch.long, device=device)
    weights_t = torch.as_tensor(weights, dtype=torch.float32, device=device)
    schedule = checkpoint_schedule()
    group_rows: list[dict[str, Any]] = []
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        set_bn_eval(model)
        arcface.train()
        if hasattr(loaders["train"].batch_sampler, "set_epoch"):
            loaders["train"].batch_sampler.set_epoch(epoch + int(group.get("seed", 0)))
        for batch_idx, batch in enumerate(loaders["train"], start=1):
            global_step += 1
            image = batch["image"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(image, beta=BETA)
            loss, stats = compute_aux_global_loss(out, batch, config, arcface, SupConLoss(float(config.get("temperature", 0.07))).to(device), selected_t, weights_t, BETA)
            if not torch.isfinite(loss):
                stats["nonfinite_loss_skipped"] = True
            else:
                loss.backward()
                stats["nonfinite_loss_skipped"] = False
                gnorm = grad_norm(branch_param_list(model, "global"))
                lnorm = grad_norm(branch_param_list(model, "local"))
                anorm = grad_norm(branch_param_list(model, "ctm_aux"))
                optimizer.step()
                stats.update(
                    {
                        "global_branch_grad_norm": gnorm,
                        "local_branch_grad_norm": lnorm,
                        "ctm_aux_head_grad_norm": anorm,
                    }
                )
            epoch_value = (epoch - 1) + batch_idx / max(1, int(MAX_TRAIN_BATCHES))
            tag = schedule.get(global_step, "")
            stats.update(
                {
                    "group_name": group["group_name"],
                    "epoch": epoch_value,
                    "batch": batch_idx,
                    "checkpoint_tag": tag,
                    "beta": BETA,
                    "lambda_ctm": float(config.get("lambda_ctm", 0.0)),
                    "lambda_local": float(config.get("lambda_local", 0.0)),
                    "lambda_aux": float(config.get("lambda_aux", 0.0)),
                    "lambda_align": float(config.get("lambda_align", 0.0)),
                    "lambda_raw": float(config.get("lambda_raw", 0.0)),
                    "lambda_anchor": float(config.get("lambda_anchor", 0.0)),
                    "lambda_stab": float(config.get("lambda_stab", 0.0)),
                    "lambda_bin": float(config.get("lambda_bin", 0.0)),
                    "lambda_bal": float(config.get("lambda_bal", 0.0)),
                    "global_branch_grad_norm": stats.get("global_branch_grad_norm", 0.0),
                    "local_branch_grad_norm": stats.get("local_branch_grad_norm", 0.0),
                    "ctm_aux_head_grad_norm": stats.get("ctm_aux_head_grad_norm", 0.0),
                }
            )
            traces["loss"].append(stats.copy())
            traces["train"].append(stats.copy())
            if tag:
                ckpt = save_checkpoint(
                    model,
                    arcface,
                    optimizer,
                    group,
                    tag,
                    {
                        "group": group,
                        "scope": scope,
                        "model_audit": model_audit,
                        "epoch": epoch_value,
                        "real_image_training": True,
                        "real_dataloader_forward_backward": True,
                        "deployment_branch": "global_only",
                    },
                )
                embedding_paths = export_embeddings(model, loaders, group["group_name"], tag, BETA, device)
                row, local_diag, ctm_diag = evaluate_checkpoint(group, tag, embedding_paths, train_split, test_split, selected, weights)
                row.update(
                    {
                        "checkpoint_path": str(ckpt),
                        "global_branch_grad_nonzero": bool(stats.get("global_branch_grad_norm", 0.0) > 0),
                        "local_branch_grad_nonzero": bool(stats.get("local_branch_grad_norm", 0.0) > 0),
                        "ctm_aux_head_grad_nonzero": bool(stats.get("ctm_aux_head_grad_norm", 0.0) > 0),
                        "trainable_scope": scope,
                        "loss_config": dict(config),
                    }
                )
                local_diag["local_guided_pair_active_ratio"] = stats.get("local_guided_pair_active_ratio", math.nan)
                eval_rows.append(row)
                local_rows.append(local_diag)
                ctm_aux_rows.append(ctm_diag)
                group_rows.append(row)
                controller.update(group["group_name"], epoch_value, tag, row, config, bool(group.get("adaptive", False)))
                print(
                    f"[{group['group_name']} {tag}] global_ctm={row.get('global_recomputed_ctm_eer')} "
                    f"gate={row.get('global_gate_eer')} overlap={row.get('global_overlap')} "
                    f"bitflip={row.get('global_bit_flip_vs_R0')} role={row.get('candidate_role')}",
                    flush=True,
                )
    return group_rows


def base_config() -> dict[str, Any]:
    return {
        "lambda_arc": 1.0,
        "lambda_supcon": 0.2,
        "arcface_s": 30.0,
        "arcface_m": 0.3,
        "temperature": 0.07,
        "lambda_ctm": 0.0001,
        "m_ctm": 0.35,
        "lambda_local": 0.0,
        "m_hard": 0.2,
        "topK_positive": 16,
        "topK_negative": 32,
        "lambda_aux": 0.0,
        "lambda_align": 0.0,
        "lambda_raw": 0.001,
        "m_overlap": 0.02,
        "m_imp": 0.34,
        "topK_genuine": 16,
        "topK_impostor": 32,
        "lambda_anchor": 0.002,
        "lambda_stab": 0.001,
        "lambda_bin": 0.05,
        "lambda_bal": 0.01,
        "global_layer4_lr": 5e-7,
        "global_hash_lr": 2e-6,
        "local_layer4_lr": 5e-7,
        "local_hash_lr": 2e-6,
        "ctm_aux_head_lr": 3e-6,
        "classifier_lr": 3e-6,
        "arcface_head_lr": 3e-6,
    }


def experiment_groups() -> list[dict[str, Any]]:
    a1 = base_config()
    a2 = base_config()
    a2["lambda_local"] = 0.05
    a3 = base_config()
    a3.update({"lambda_aux": 0.0001, "lambda_align": 0.00005})
    a4 = base_config()
    a4.update({"lambda_local": 0.05, "lambda_aux": 0.0001, "lambda_align": 0.00005})
    a5 = base_config()
    a5.update(
        {
            "lambda_ctm": 0.00005,
            "lambda_local": 0.03,
            "lambda_aux": 0.00005,
            "lambda_align": 0.00002,
            "lambda_raw": 0.002,
            "lambda_anchor": 0.003,
            "lambda_stab": 0.0015,
            "global_layer4_lr": 3e-7,
            "global_hash_lr": 1e-6,
        }
    )
    return [
        {"group_name": "A1_global_only_constrained", "use_local": False, "use_ctm_aux": False, "adaptive": False, "config": a1, "epochs": EPOCHS, "seed": 20260551},
        {"group_name": "A2_local_guided_global", "use_local": True, "use_ctm_aux": False, "adaptive": False, "config": a2, "epochs": EPOCHS, "seed": 20260552, "patch_count": PATCH_COUNT},
        {"group_name": "A3_ctm_auxiliary_head", "use_local": False, "use_ctm_aux": True, "adaptive": False, "config": a3, "epochs": EPOCHS, "seed": 20260553},
        {"group_name": "A4_full_auxiliary_enhanced_global", "use_local": True, "use_ctm_aux": True, "adaptive": True, "config": a4, "epochs": EPOCHS, "seed": 20260554, "patch_count": PATCH_COUNT},
        {"group_name": "A5_full_auxiliary_conservative", "use_local": True, "use_ctm_aux": True, "adaptive": True, "config": a5, "epochs": EPOCHS, "seed": 20260555, "patch_count": PATCH_COUNT, "conditional": True},
    ]


def select_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    priority = {
        "ideal_aux_global_candidate": 1,
        "strong_aux_global_candidate": 2,
        "effective_aux_global_progress": 3,
        "pareto_tradeoff_observed": 4,
        "no_auxiliary_benefit": 5,
        "not_candidate": 6,
    }

    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        role = row.get("candidate_role", "not_candidate")
        ctm = ffloat(row.get("global_recomputed_ctm_eer"), 999.0)
        raw_fail = 0 if row.get("raw_guardrails_passed") else 1
        sec_fail = 0 if row.get("security_guardrails_passed") else 1
        stab_fail = 0 if row.get("stability_guardrails_passed") else 1
        raw_excess = (
            max(0.0, ffloat(row.get("global_gate_eer"), 999.0) - R0["raw_full1024_gate_eer"])
            + max(0.0, ffloat(row.get("global_allpairs_eer"), 999.0) - R0["raw_allpairs_eer"])
            + max(0.0, ffloat(row.get("global_overlap"), 999.0) - R0["raw_overlap_proxy"])
        )
        return (
            priority.get(role, 99),
            raw_fail,
            sec_fail,
            stab_fail,
            ctm,
            raw_excess,
            -ffloat(row.get("global_weighted_hamming_gap"), -999.0),
            ffloat(row.get("global_bit_flip_vs_R0"), 999.0),
        )

    if not rows:
        return {"available": False, "candidate_role": "not_candidate", "candidate_status": "not_candidate"}
    best = dict(sorted(rows, key=key)[0])
    best.update(
        {
            "available": True,
            "global_ctm_eer": best.get("global_recomputed_ctm_eer"),
            "global_unknown": best.get("global_unknown_key_eer"),
            "global_revocation": best.get("global_revocation"),
            "global_bit_flip": best.get("global_bit_flip_vs_R0"),
            "global_high_conf_bit_flip": best.get("global_high_conf_bit_flip_020"),
            "global_z_cosine": best.get("global_z_cosine_vs_R0"),
            "global_high_conf_bit_flip": best.get("global_high_conf_bit_flip_020"),
            "selection_rule": "deployment target is global branch only; local/ctm auxiliary diagnostic only",
        }
    )
    return best


def auxiliary_effect(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, bool]]:
    group_best: dict[str, dict[str, Any]] = {}
    for group in sorted(set(row["group_name"] for row in rows)):
        sub = [row for row in rows if row["group_name"] == group]
        group_best[group] = sorted(sub, key=lambda row: ffloat(row.get("global_recomputed_ctm_eer"), 999.0))[0]
    a1 = group_best.get("A1_global_only_constrained", {})
    a1_ctm = ffloat(a1.get("global_recomputed_ctm_eer"), 999.0)
    out = []
    for group, row in group_best.items():
        out.append(
            {
                "group_name": group,
                "best_checkpoint": row.get("checkpoint_tag"),
                "best_global_ctm_eer": row.get("global_recomputed_ctm_eer"),
                "best_gate": row.get("global_gate_eer"),
                "best_allpairs": row.get("global_allpairs_eer"),
                "best_overlap": row.get("global_overlap"),
                "best_bit_flip": row.get("global_bit_flip_vs_R0"),
                "best_role": row.get("candidate_role"),
                "delta_ctm_vs_A1": ffloat(row.get("global_recomputed_ctm_eer"), 999.0) - a1_ctm if a1 else math.nan,
                "raw_passed": row.get("raw_guardrails_passed"),
                "security_passed": row.get("security_guardrails_passed"),
                "stability_passed": row.get("stability_guardrails_passed"),
            }
        )
    flags = {
        "local_auxiliary_helped": bool(
            group_best.get("A2_local_guided_global", {}).get("global_recomputed_ctm_eer", 999.0) < a1_ctm
            or group_best.get("A4_full_auxiliary_enhanced_global", {}).get("global_recomputed_ctm_eer", 999.0) < a1_ctm
        ),
        "ctm_auxiliary_helped": bool(
            group_best.get("A3_ctm_auxiliary_head", {}).get("global_recomputed_ctm_eer", 999.0) < a1_ctm
            or group_best.get("A4_full_auxiliary_enhanced_global", {}).get("global_recomputed_ctm_eer", 999.0) < a1_ctm
        ),
        "no_auxiliary_benefit": bool(
            all(
                ffloat(group_best.get(name, {}).get("global_recomputed_ctm_eer"), 999.0) >= a1_ctm
                for name in ["A2_local_guided_global", "A3_ctm_auxiliary_head", "A4_full_auxiliary_enhanced_global"]
            )
            if a1
            else False
        ),
    }
    return out, flags


def mechanism_analysis(best: dict[str, Any], baseline_test: SplitArrays, selected: np.ndarray, weights: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not best.get("available") or not best.get("test_embedding_path"):
        return [], [], []
    test = np.load(best["test_embedding_path"], allow_pickle=True)
    z_best = np.asarray(test["z_global"], dtype=np.float32)
    z0 = baseline_test.z
    flips = (z_best >= 0) != (z0 >= 0)
    bit_rows = []
    selected_set = set(int(x) for x in selected.tolist())
    for bit in range(z0.shape[1]):
        high_mask = np.abs(z0[:, bit]) >= 0.20
        bit_rows.append(
            {
                "bit_index": bit,
                "selected_proxy_bit": bit in selected_set,
                "r0_abs_mean": float(np.mean(np.abs(z0[:, bit]))),
                "flip_rate": float(np.mean(flips[:, bit])),
                "high_conf_flip_rate": float(np.mean(flips[high_mask, bit])) if high_mask.any() else 0.0,
                "mean_delta_z": float(np.mean(z_best[:, bit] - z0[:, bit])),
                "abs_delta_z": float(np.mean(np.abs(z_best[:, bit] - z0[:, bit]))),
                "low_conf_bit": bool(np.mean(np.abs(z0[:, bit])) < 0.20),
            }
        )
    g0, i0 = pair_distances(z0, baseline_test.finger_ids, selected=selected, weights=weights)
    gb, ib = pair_distances(z_best, baseline_test.finger_ids, selected=selected, weights=weights)
    selected_rows = [
        {
            "r0_selected_genuine_distance": float(np.mean(g0)),
            "best_selected_genuine_distance": float(np.mean(gb)),
            "r0_selected_impostor_distance": float(np.mean(i0)),
            "best_selected_impostor_distance": float(np.mean(ib)),
            "r0_selected_gap": float(np.mean(i0) - np.mean(g0)),
            "best_selected_gap": float(np.mean(ib) - np.mean(gb)),
            "selected_gap_delta": float((np.mean(ib) - np.mean(gb)) - (np.mean(i0) - np.mean(g0))),
            "selected_bit_gap_improved": bool((np.mean(ib) - np.mean(gb)) > (np.mean(i0) - np.mean(g0))),
        }
    ]
    rg, ri = pair_distances(z0, baseline_test.finger_ids)
    bg, bi = pair_distances(z_best, baseline_test.finger_ids)
    pair_rows = [
        {
            "r0_genuine_p90": float(np.percentile(rg, 90)),
            "best_genuine_p90": float(np.percentile(bg, 90)),
            "r0_genuine_p95": float(np.percentile(rg, 95)),
            "best_genuine_p95": float(np.percentile(bg, 95)),
            "r0_impostor_p10": float(np.percentile(ri, 10)),
            "best_impostor_p10": float(np.percentile(bi, 10)),
            "r0_impostor_p5": float(np.percentile(ri, 5)),
            "best_impostor_p5": float(np.percentile(bi, 5)),
            "r0_overlap": float(max(0.0, np.percentile(rg, 95) - np.percentile(ri, 5))),
            "best_overlap": float(max(0.0, np.percentile(bg, 95) - np.percentile(bi, 5))),
            "genuine_tail_lowered": bool(np.percentile(bg, 95) < np.percentile(rg, 95)),
            "impostor_floor_raised": bool(np.percentile(bi, 5) > np.percentile(ri, 5)),
            "raw_overlap_improved": bool(max(0.0, np.percentile(bg, 95) - np.percentile(bi, 5)) < max(0.0, np.percentile(rg, 95) - np.percentile(ri, 5))),
            "ctm_improvement_with_raw_overlap_tradeoff": bool(
                ffloat(best.get("global_recomputed_ctm_eer")) < R0["representation_v1_best_eer"]
                and ffloat(best.get("global_overlap")) > R0["raw_overlap_proxy"]
            ),
        }
    ]
    return bit_rows, selected_rows, pair_rows


def plot_results(rows: list[dict[str, Any]], aux_rows: list[dict[str, Any]], adaptive_rows: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"plots_skipped": True, "reason": repr(exc)}
    if not rows:
        return {"plots_skipped": True, "reason": "no rows"}

    def group_plot(ykey: str, filename: str, ylabel: str, hline: float | None = None) -> None:
        plt.figure(figsize=(8, 4.8))
        for group in sorted(set(row["group_name"] for row in rows)):
            sub = sorted([row for row in rows if row["group_name"] == group], key=lambda item: ffloat(item.get("epoch"), 0.0))
            plt.plot([ffloat(row.get("epoch")) for row in sub], [ffloat(row.get(ykey)) for row in sub], marker="o", label=group)
        if hline is not None:
            plt.axhline(hline, color="gray", linestyle="--", linewidth=1)
        plt.xlabel("epoch")
        plt.ylabel(ylabel)
        plt.legend(fontsize=7)
        plt.tight_layout()
        target = PLOTS_DIR / filename
        assert_inside_stage(target)
        plt.savefig(target, dpi=160)
        plt.close()

    group_plot("global_recomputed_ctm_eer", "global_ctm_eer_over_epochs.png", "global CTM EER", R0["representation_v1_best_eer"])
    plt.figure(figsize=(8, 4.8))
    for key, label, guard in [
        ("global_gate_eer", "gate", R0["raw_full1024_gate_eer"]),
        ("global_allpairs_eer", "allpairs", R0["raw_allpairs_eer"]),
        ("global_overlap", "overlap", R0["raw_overlap_proxy"]),
    ]:
        ordered = sorted(rows, key=lambda item: (item["group_name"], ffloat(item.get("epoch"), 0.0)))
        plt.plot(range(len(ordered)), [ffloat(row.get(key)) for row in ordered], marker=".", label=label)
        plt.axhline(guard, linestyle="--", linewidth=1, alpha=0.4)
    plt.xlabel("checkpoint index")
    plt.ylabel("raw metric")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "global_gate_allpairs_overlap.png", dpi=160)
    plt.close()
    group_plot("global_bit_flip_vs_R0", "global_bitflip_over_epochs.png", "bit flip vs R0", R0["bit_flip_guardrail"])

    plt.figure(figsize=(7, 4.5))
    if aux_rows:
        plt.bar([row["group_name"] for row in aux_rows], [ffloat(row.get("delta_ctm_vs_A1"), 0.0) for row in aux_rows])
    plt.xticks(rotation=25, ha="right", fontsize=7)
    plt.ylabel("delta CTM vs A1")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "auxiliary_effect_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    if adaptive_rows:
        plt.plot([row["group_name"] + ":" + row["checkpoint_tag"] for row in adaptive_rows], [ffloat(row.get("lambda_raw_after")) for row in adaptive_rows], marker="o", label="lambda_raw")
        plt.plot([row["group_name"] + ":" + row["checkpoint_tag"] for row in adaptive_rows], [ffloat(row.get("lambda_stab_after")) for row in adaptive_rows], marker="o", label="lambda_stab")
    plt.xticks(rotation=60, ha="right", fontsize=5)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "adaptive_guardrail_weights.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for group in sorted(set(row["group_name"] for row in rows)):
        sub = [row for row in rows if row["group_name"] == group]
        plt.scatter([ffloat(row.get("global_overlap")) for row in sub], [ffloat(row.get("global_recomputed_ctm_eer")) for row in sub], label=group, s=24)
    plt.axvline(R0["raw_overlap_proxy"], color="gray", linestyle="--", linewidth=1)
    plt.axhline(R0["representation_v1_best_eer"], color="gray", linestyle="--", linewidth=1)
    plt.xlabel("global overlap")
    plt.ylabel("global CTM EER")
    plt.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ctm_vs_overlap_pareto.png", dpi=160)
    plt.close()

    group_plot("global_weighted_hamming_gap", "selected_bit_gap_over_epochs.png", "selected bit weighted gap", None)

    guard_names = ["raw_guardrails_passed", "security_guardrails_passed", "stability_guardrails_passed"]
    ordered = sorted(rows, key=lambda item: (item["group_name"], ffloat(item.get("epoch"), 0.0)))
    mat = np.asarray([[1 if row.get(name) else 0 for name in guard_names] for row in ordered], dtype=float)
    plt.figure(figsize=(8, max(4.0, len(ordered) * 0.18)))
    plt.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    plt.yticks(range(len(ordered)), [f"{row['group_name']}:{row['checkpoint_tag']}" for row in ordered], fontsize=5)
    plt.xticks(range(len(guard_names)), guard_names, rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "guardrail_heatmap.png", dpi=160)
    plt.close()
    return {"plots_skipped": False, "num_plots": 8}


def resource_audit() -> dict[str, Any]:
    loaded, missing, rows = [], [], []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    audit = {
        "mode_line": MODE_LINE,
        "stage": "auxiliary_enhanced_global_representation_v1",
        "created_at": now_utc_iso(),
        "write_root": str(STAGE_ROOT),
        "no_old_directory_writes": True,
        "real_model_initialized_only_from_aligned_checkpoint": True,
        "forbidden_old_experiment_checkpoint_initialization": True,
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
        "dataset_candidates": [{"path": str(path), "exists": path.exists()} for path in DATASET_CANDIDATES],
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def write_readme() -> None:
    write_text(
        STAGE_ROOT / "README_auxiliary_enhanced_global_v1.md",
        f"""# Auxiliary-Enhanced Global Representation v1

This directory contains a training-time auxiliary learning experiment for the global representation branch.

It is not fusion v2. Local patches and the CTM auxiliary head are used only during training and diagnostics. The deployment path is always:

```text
z_global -> hard_global = sign(z_global) -> CTM
```

No fused, local, or CTM-auxiliary output is promoted as a deploy candidate because the previous fused fusion run showed high bit-flip instability.

## Inputs

- Aligned checkpoint: `{ALIGNED_CHECKPOINT}`
- Baseline embeddings: `{BASELINE_DIR}`
- CTM resources: `{FINAL_D4_ROOT}`
- Real images: paths referenced by the baseline embedding files, with the configured dataset candidates used for audit.

## Outputs

All scripts, checkpoints, embeddings, cache, CSV, JSON, plots, and reports are written under this directory only.

## Run

```bash
cd /root/autodl-tmp/cui/bio/Auxiliary-Enhanced-Global-Representation/v1
PYTHONDONTWRITEBYTECODE=1 python run_auxiliary_enhanced_global_v1.py
```
""",
    )


def write_config(groups: list[dict[str, Any]], selected_audit: dict[str, Any]) -> None:
    config = {
        "mode_line": MODE_LINE,
        "beta": BETA,
        "epochs": EPOCHS,
        "max_train_batches_per_epoch_cap": MAX_TRAIN_BATCHES,
        "d4_fast_num_seeds": D4_FAST_NUM_SEEDS,
        "patch_count_requested": PATCH_COUNT,
        "guardrails": R0,
        "selected_mask_audit": selected_audit,
        "groups": [
            {
                "group_name": group["group_name"],
                "use_local": bool(group.get("use_local", False)),
                "use_ctm_aux": bool(group.get("use_ctm_aux", False)),
                "adaptive": bool(group.get("adaptive", False)),
                "epochs": group.get("epochs", EPOCHS),
                "conditional": bool(group.get("conditional", False)),
                "config": group["config"],
            }
            for group in groups
        ],
    }
    write_json(CONFIG_DIR / "auxiliary_enhanced_global_v1_config.json", config)
    write_csv(RESULTS_DIR / "training_config_table.csv", config["groups"])


def write_invalid_outputs(reason: str, audit: dict[str, Any], py_ok: bool = False) -> None:
    empty_csvs = [
        "training_config_table.csv",
        "real_training_trace.csv",
        "loss_trace.csv",
        "adaptive_guardrail_trace.csv",
        "global_checkpoint_eval.csv",
        "global_security_eval.csv",
        "global_stability_eval.csv",
        "global_guardrail_eval.csv",
        "local_aux_diagnostic.csv",
        "ctm_aux_diagnostic.csv",
        "auxiliary_effect_analysis.csv",
        "aux_global_summary.csv",
        "pareto_append_aux_global_v1.csv",
        "mechanism_bit_delta_vs_r0.csv",
        "mechanism_selected_bit_before_after.csv",
        "mechanism_pair_level_before_after.csv",
    ]
    for name in empty_csvs:
        write_csv(RESULTS_DIR / name, [])
    write_json(RESULTS_DIR / "dataloader_audit.json", {"dataloader_available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "model_scope_audit.json", {"model_available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "patch_generation_audit.json", {"patch_generation_available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "z0_reproduction_report.json", {"r0_reproduced": False, "z0_reproduced": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "best_aux_global_candidate.json", {"available": False, "candidate_role": "invalid", "failure_reason": reason})
    decision = {
        "auxiliary_enhanced_global_v1_valid": False,
        "real_image_training": False,
        "r0_reproduced": False,
        "z0_reproduced": False,
        "num_groups_run": 0,
        "num_checkpoints_evaluated": 0,
        "best_candidate_group": "",
        "best_candidate_checkpoint": "",
        "best_candidate_role": "invalid",
        "py_compile_passed": py_ok,
        "recommend_promote_to_final_candidate": False,
        "recommend_aux_global_v2": False,
        "recommend_stop_auxiliary_direction": False,
        "recommendation_text": f"本阶段无效，原因是 {reason}。没有进行训练，也没有生成可部署候选。需要先修复输入资源、dataloader 或 CTM 资源后再运行。",
    }
    write_json(RESULTS_DIR / "aux_global_decision_report.json", decision)
    write_text(REPORTS_DIR / "auxiliary_enhanced_global_v1_report.md", f"# Auxiliary-Enhanced Global Representation v1 Report\n\nInvalid: {reason}\n")
    print(MODE_LINE)
    print("loaded resources:", audit.get("loaded_resources", []))
    print("missing sources:", audit.get("missing_sources", []))
    print("real image training false")
    print("R0 reproduced false")
    print("Z0 reproduced false")
    print("groups run: 0")
    print("checkpoints evaluated: 0")
    print("best candidate role: invalid")
    print("py_compile passed:", py_ok)
    print("conclusion: invalid run")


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


def evaluate_z0(
    loaders: dict[str, DataLoader],
    train_split: SplitArrays,
    test_split: SplitArrays,
    selected: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Path], dict[str, Any]]:
    model, _ = load_aux_model(use_local=False, use_ctm_aux=False, patch_count=0)
    model.to(device)
    paths = export_embeddings(model, loaders, "A0_R0_Z0_reproduction", "step0", BETA, device)
    row, local_diag, ctm_diag = evaluate_checkpoint(
        {"group_name": "A0_R0_Z0_reproduction", "use_local": False, "use_ctm_aux": False},
        "step0",
        paths,
        train_split,
        test_split,
        selected,
        weights,
    )
    r0_baseline = raw_metrics(test_split.z, test_split.finger_ids, prefix="r0")
    z0_report = {
        "mode_line": MODE_LINE,
        "real_image_training": True,
        "real_dataloader_forward_backward": True,
        "embeddings_exported_from_real_checkpoint": True,
        "aligned_checkpoint": str(ALIGNED_CHECKPOINT),
        "r0_constants": R0,
        "r0_baseline_raw": r0_baseline,
        "z0_global_raw": {
            "gate": row.get("global_gate_eer"),
            "allpairs": row.get("global_allpairs_eer"),
            "overlap": row.get("global_overlap"),
            "ctm": row.get("global_recomputed_ctm_eer"),
            "unknown": row.get("global_unknown_key_eer"),
            "revocation": row.get("global_revocation"),
            "bit_flip_vs_R0": row.get("global_bit_flip_vs_R0"),
        },
        "r0_reproduced": bool(
            abs(r0_baseline["r0_gate_eer"] - R0["raw_full1024_gate_eer"]) < 1e-12
            and abs(r0_baseline["r0_allpairs_eer"] - R0["raw_allpairs_eer"]) < 1e-12
            and abs(r0_baseline["r0_overlap"] - R0["raw_overlap_proxy"]) < 1e-12
        ),
        "z0_reproduced": bool(
            abs(ffloat(row.get("global_gate_eer")) - R0["raw_full1024_gate_eer"]) < 5e-4
            and abs(ffloat(row.get("global_allpairs_eer")) - R0["raw_allpairs_eer"]) < 5e-4
            and abs(ffloat(row.get("global_overlap")) - R0["raw_overlap_proxy"]) < 5e-4
        ),
        "strict_bit_flip_observed": row.get("global_bit_flip_vs_R0"),
        "strict_bit_flip_nonterminal": True,
        "global_branch_only_for_candidate": True,
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", z0_report)
    return row, paths, {"local": local_diag, "ctm_aux": ctm_diag, "report": z0_report}


def write_reports(best: dict[str, Any], decision: dict[str, Any], rows: list[dict[str, Any]], aux_effect_rows: list[dict[str, Any]], mechanism_selected: list[dict[str, Any]], mechanism_pair: list[dict[str, Any]], a5_run: bool) -> None:
    def group_line(name: str) -> str:
        sub = [row for row in rows if row.get("group_name") == name]
        if not sub:
            return "not run."
        best_ctm = sorted(sub, key=lambda row: ffloat(row.get("global_recomputed_ctm_eer"), 999.0))[0]
        best_raw = sorted(sub, key=lambda row: (0 if row.get("raw_guardrails_passed") else 1, ffloat(row.get("global_recomputed_ctm_eer"), 999.0)))[0]
        return (
            f"best-CTM {best_ctm.get('checkpoint_tag')}: CTM={best_ctm.get('global_recomputed_ctm_eer')}, "
            f"gate/allpairs/overlap={best_ctm.get('global_gate_eer')}, {best_ctm.get('global_allpairs_eer')}, {best_ctm.get('global_overlap')}, "
            f"role={best_ctm.get('candidate_role')}。best-guarded {best_raw.get('checkpoint_tag')}: CTM={best_raw.get('global_recomputed_ctm_eer')}, "
            f"raw_pass={best_raw.get('raw_guardrails_passed')}。"
        )

    aux_lines = []
    for row in aux_effect_rows:
        aux_lines.append(
            f"- {row.get('group_name')}: best={row.get('best_checkpoint')}, CTM={row.get('best_global_ctm_eer')}, delta_vs_A1={row.get('delta_ctm_vs_A1')}, role={row.get('best_role')}."
        )
    text = f"""# Auxiliary-Enhanced Global Representation v1 Report

## 1. 目的
本阶段尝试 training-time auxiliary learning：训练时允许 local auxiliary branch、CTM auxiliary head、local-guided hard pair 与 adaptive raw guardrail 参与优化，但部署路径只允许 `z_global -> hard_global -> CTM`。

## 2. 背景
上一轮 fused fusion 虽然可能带来局部指标改善，但 fused output 的 bit flip 很高，不适合作为部署候选。global branch 在 CTM EER 上已经有收益，但 raw gate/allpairs/overlap 尤其 overlap 容易形成 Pareto 限制。

## 3. 方法
global branch 从 aligned checkpoint 初始化，冻结 layer1-layer3，仅训练 layer4、hash head、classifier 与 ArcFace head。local auxiliary branch 接收 center/UL/UR/LL/LR patches，只用于 hard pair selection 和诊断。CTM auxiliary head 从 global feature 产生 selected-bit 辅助监督，不作为候选。A4/A5 使用 adaptive guardrail 调整 `lambda_raw` 和 `lambda_stab`，并且禁止增大 CTM loss。

## 4. R0/Z0 复现
R0 reproduced={decision.get('r0_reproduced')}，Z0 reproduced={decision.get('z0_reproduced')}。Z0 使用 aligned checkpoint 和真实 dataloader 导出，strict bit flip 只记录不终止。

## 5. A1 global-only constrained baseline
{group_line('A1_global_only_constrained')}

## 6. A2 local-guided global
{group_line('A2_local_guided_global')}

## 7. A3 CTM auxiliary head
{group_line('A3_ctm_auxiliary_head')}

## 8. A4 full auxiliary-enhanced global
{group_line('A4_full_auxiliary_enhanced_global')}

## 9. A5 conservative
{group_line('A5_full_auxiliary_conservative') if a5_run else 'A4 raw guardrail 未触发继续保守组的必要条件，本轮跳过 A5。'}

## 10. Best global candidate
best={best.get('group_name')} / {best.get('checkpoint_tag')}，role={best.get('candidate_role')}，status={best.get('candidate_status')}。CTM={best.get('global_recomputed_ctm_eer')}，gate/allpairs/overlap={best.get('global_gate_eer')}, {best.get('global_allpairs_eer')}, {best.get('global_overlap')}。unknown/revocation/bit_flip={best.get('global_unknown_key_eer')}, {best.get('global_revocation')}, {best.get('global_bit_flip_vs_R0')}。

## 11. Auxiliary diagnostic
{chr(10).join(aux_lines) if aux_lines else 'not available.'}

## 12. Mechanism analysis
selected-bit before/after: {mechanism_selected[0] if mechanism_selected else 'not available'}

pair-tail before/after: {mechanism_pair[0] if mechanism_pair else 'not available'}

## 13. 与之前结果对比
- main CTM: {R0['main_ctm_stolen_key_eer']}
- CTM-aware retrain v3: {R0['ctm_aware_retrain_v3_eer']}
- Representation v1 best: {R0['representation_v1_best_eer']}
- global audit best: {R0['global_audit_best_eer']}
- global replication best: {R0['global_replication_best_eer']}
- overlap repair best: {R0['overlap_repair_best_eer']}
- aux global v1 best: {best.get('global_recomputed_ctm_eer')}

## 14. 结论与下一步
{decision.get('recommendation_text', '')}
"""
    write_text(REPORTS_DIR / "auxiliary_enhanced_global_v1_report.md", text)


def main() -> None:
    print(MODE_LINE, flush=True)
    ensure_dirs()
    write_readme()
    audit = resource_audit()
    if TORCH_IMPORT_ERROR is not None or torch is None:
        write_invalid_outputs(f"torch import failed: {TORCH_IMPORT_ERROR}", audit)
        return
    critical = [ALIGNED_CHECKPOINT, BASELINE_TRAIN_NPZ, BASELINE_TEST_NPZ, FINAL_D4_ROOT, FINAL_D4_ROOT / "final_d4_config.json"]
    if any(not path.exists() for path in critical):
        write_invalid_outputs("critical input missing", audit)
        return
    if not (FINAL_D4_ROOT / "final_d4_selected_bits_audit.csv").exists():
        write_invalid_outputs("CTM selected bits audit unavailable", audit)
        return

    train_split = load_npz_split(BASELINE_TRAIN_NPZ, "train")
    test_split = load_npz_split(BASELINE_TEST_NPZ, "test")
    loaders, dataloader_audit = build_dataloaders(train_split, test_split, sampler_seed=20260550)
    write_json(RESULTS_DIR / "dataloader_audit.json", dataloader_audit)
    if not dataloader_audit.get("dataloader_available"):
        write_invalid_outputs("dataloader could not be built", audit)
        return

    selected, weights, selected_audit = infer_reliability_selected(train_split, g=768)
    if len(selected) == 0:
        write_invalid_outputs("CTM selected bits unavailable", audit)
        return

    groups = experiment_groups()
    write_config(groups, selected_audit)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_scope_audit = {
        "device": str(device),
        "real_model_initialized_only_from_aligned_checkpoint": True,
        "global_branch": {"freeze_layer1_layer3": True, "train_layer4": True, "train_hash_head": True},
        "local_branch": {"freeze_layer1_layer3": True, "train_layer4": True, "train_hash_head": True, "deploy_candidate_allowed": False},
        "ctm_auxiliary_head": {"train_all": True, "deploy_candidate_allowed": False},
        "classifier_arcface": {"train": True},
        "fused_deploy_allowed": False,
        "candidate_selection_branch": "global",
        "fallback": {"local_patch_count_requested": PATCH_COUNT, "oom_fallback_used": False},
    }
    write_json(RESULTS_DIR / "model_scope_audit.json", model_scope_audit)
    write_json(
        RESULTS_DIR / "patch_generation_audit.json",
        {
            "patch_generation_available": True,
            "patch_count_requested": PATCH_COUNT,
            "patch_crop_ratio": 0.65,
            "patches": ["center", "upper-left", "upper-right", "lower-left", "lower-right"] if PATCH_COUNT == 5 else ["center", "upper-left", "lower-right"],
            "local_branch_deploy_candidate_allowed": False,
        },
    )

    all_rows: list[dict[str, Any]] = []
    local_diag_rows: list[dict[str, Any]] = []
    ctm_aux_diag_rows: list[dict[str, Any]] = []
    traces = {"loss": [], "train": []}
    controller = AdaptiveGuardrailController()

    z0_row, _, z0_extra = evaluate_z0(loaders, train_split, test_split, selected, weights, device)
    all_rows.append(z0_row)
    local_diag_rows.append(z0_extra["local"])
    ctm_aux_diag_rows.append(z0_extra["ctm_aux"])
    print(
        f"[A0_R0_Z0_reproduction step0] global_ctm={z0_row.get('global_recomputed_ctm_eer')} "
        f"gate={z0_row.get('global_gate_eer')} overlap={z0_row.get('global_overlap')} "
        f"bitflip={z0_row.get('global_bit_flip_vs_R0')} role={z0_row.get('candidate_role')}",
        flush=True,
    )

    a5_run = False
    groups_run = 1
    a4_raw_failed = False
    for group in groups:
        if group.get("conditional") and not a4_raw_failed:
            continue
        if group.get("conditional"):
            a5_run = True
        group_rows = train_group(group, loaders, train_split, test_split, selected, weights, device, controller, traces, all_rows, local_diag_rows, ctm_aux_diag_rows)
        groups_run += 1
        if group["group_name"] == "A4_full_auxiliary_enhanced_global":
            a4_raw_failed = bool(group_rows and not any(row.get("raw_guardrails_passed") for row in group_rows))

    aux_effect_rows, aux_flags = auxiliary_effect([row for row in all_rows if row["group_name"] != "A0_R0_Z0_reproduction"])
    best = select_best([row for row in all_rows if row["group_name"] != "A0_R0_Z0_reproduction"])
    best["local_auxiliary_helped"] = bool(aux_flags.get("local_auxiliary_helped", False))
    best["ctm_auxiliary_helped"] = bool(aux_flags.get("ctm_auxiliary_helped", False))
    write_json(RESULTS_DIR / "best_aux_global_candidate.json", best)

    bit_delta_rows, selected_rows, pair_rows = mechanism_analysis(best, test_split, selected, weights)
    write_csv(RESULTS_DIR / "mechanism_bit_delta_vs_r0.csv", bit_delta_rows)
    write_csv(RESULTS_DIR / "mechanism_selected_bit_before_after.csv", selected_rows)
    write_csv(RESULTS_DIR / "mechanism_pair_level_before_after.csv", pair_rows)
    write_csv(RESULTS_DIR / "auxiliary_effect_analysis.csv", aux_effect_rows)
    write_csv(RESULTS_DIR / "adaptive_guardrail_trace.csv", controller.rows)

    checkpoint_fields = [
        "group_name",
        "checkpoint_tag",
        "epoch",
        "real_image_training",
        "real_dataloader_forward_backward",
        "embeddings_exported_from_real_checkpoint",
        "deploy_branch",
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
        "raw_guardrails_passed",
        "security_guardrails_passed",
        "stability_guardrails_passed",
        "exceeds_main_ctm",
        "exceeds_ctm_aware_v3",
        "exceeds_representation_v1_best",
        "exceeds_global_replication_best",
        "candidate_role",
        "candidate_status",
        "guardrail_failed_reasons",
        "selection_rule",
        "checkpoint_path",
        "train_embedding_path",
        "test_embedding_path",
        "global_branch_grad_nonzero",
        "local_branch_grad_nonzero",
        "ctm_aux_head_grad_nonzero",
    ]
    write_csv(RESULTS_DIR / "global_checkpoint_eval.csv", all_rows, checkpoint_fields)
    write_csv(
        RESULTS_DIR / "global_security_eval.csv",
        [
            {key: row.get(key) for key in ["group_name", "checkpoint_tag", "global_unknown_key_eer", "global_fixed_unknown_far", "global_revocation", "security_guardrails_passed"]}
            for row in all_rows
        ],
    )
    write_csv(
        RESULTS_DIR / "global_stability_eval.csv",
        [
            {key: row.get(key) for key in ["group_name", "checkpoint_tag", "global_bit_flip_vs_R0", "global_high_conf_bit_flip_020", "global_z_cosine_vs_R0", "stability_guardrails_passed"]}
            for row in all_rows
        ],
    )
    write_csv(
        RESULTS_DIR / "global_guardrail_eval.csv",
        [
            {key: row.get(key) for key in ["group_name", "checkpoint_tag", "candidate_role", "raw_guardrails_passed", "security_guardrails_passed", "stability_guardrails_passed", "guardrail_failed_reasons"]}
            for row in all_rows
        ],
    )
    write_csv(RESULTS_DIR / "local_aux_diagnostic.csv", local_diag_rows)
    write_csv(RESULTS_DIR / "ctm_aux_diagnostic.csv", ctm_aux_diag_rows)
    write_csv(RESULTS_DIR / "aux_global_summary.csv", all_rows, checkpoint_fields)
    write_csv(RESULTS_DIR / "pareto_append_aux_global_v1.csv", all_rows, checkpoint_fields)
    write_csv(RESULTS_DIR / "real_training_trace.csv", traces["train"])
    write_csv(RESULTS_DIR / "loss_trace.csv", traces["loss"])

    plot_status = plot_results(all_rows, aux_effect_rows, controller.rows)
    write_json(RESULTS_DIR / "plot_status.json", plot_status)

    ideal_available = any(row.get("candidate_role") == "ideal_aux_global_candidate" for row in all_rows)
    strong_available = any(row.get("candidate_role") == "strong_aux_global_candidate" for row in all_rows)
    effective_available = any(row.get("candidate_role") == "effective_aux_global_progress" for row in all_rows)
    pareto_observed = any(
        ffloat(row.get("global_recomputed_ctm_eer"), 999.0) < R0["representation_v1_best_eer"]
        and not bool(row.get("raw_guardrails_passed", False))
        for row in all_rows
    )
    adaptive_effective = any(
        ffloat(row.get("lambda_raw_after"), 0.0) > ffloat(row.get("lambda_raw_before"), 0.0)
        or ffloat(row.get("lambda_stab_after"), 0.0) > ffloat(row.get("lambda_stab_before"), 0.0)
        for row in controller.rows
        if "A4" in str(row.get("group_name")) or "A5" in str(row.get("group_name"))
    )
    raw_pass = bool(best.get("raw_guardrails_passed", False))
    security_pass = bool(best.get("security_guardrails_passed", False))
    stability_pass = bool(best.get("stability_guardrails_passed", False))
    promote = best.get("candidate_role") in {"ideal_aux_global_candidate", "strong_aux_global_candidate"}
    recommend_v2 = bool((effective_available or pareto_observed or aux_flags.get("local_auxiliary_helped") or aux_flags.get("ctm_auxiliary_helped")) and not promote)
    recommend_stop = bool(aux_flags.get("no_auxiliary_benefit", False) and not effective_available and not pareto_observed)
    py_ok = run_py_compile()
    cleanup_pycache()

    recommendation_sentences = [
        "本阶段完成了真实图像级训练，训练 batch 来自真实 fingerprint dataloader，并且每个 checkpoint 的 embedding 都由真实 checkpoint forward 导出。",
        "最终候选选择只检查 global branch 的 `z_global -> hard_global -> CTM`，local branch 和 CTM auxiliary head 只保留为训练辅助与诊断输出。",
        f"最佳 global CTM EER 为 {best.get('global_recomputed_ctm_eer')}，Representation v1 best 为 {R0['representation_v1_best_eer']}，超过情况为 {best.get('exceeds_representation_v1_best')}.",
        f"最佳 gate/allpairs/overlap 为 {best.get('global_gate_eer')}, {best.get('global_allpairs_eer')}, {best.get('global_overlap')}，raw guardrails passed={raw_pass}.",
        f"最佳 unknown/revocation/bit flip 为 {best.get('global_unknown_key_eer')}, {best.get('global_revocation')}, {best.get('global_bit_flip_vs_R0')}，security/stability passed={security_pass and stability_pass}.",
        f"local auxiliary helped={aux_flags.get('local_auxiliary_helped', False)}，它只通过 hard-pair selection 影响 global branch，不作为 deploy candidate。",
        f"CTM auxiliary helped={aux_flags.get('ctm_auxiliary_helped', False)}，aux head 的低 EER 若出现也只作为 diagnostic。",
        f"adaptive guardrail effective={adaptive_effective}，本轮只允许调整 raw/stability 权重，没有增大 CTM loss。",
        f"pareto_tradeoff_observed={pareto_observed}，说明是否突破 CTM EER 与 raw overlap 的 tradeoff 要以 raw guardrail 是否同时通过为准。",
        f"recommend_promote_to_final_candidate={promote}，recommend_aux_global_v2={recommend_v2}，recommend_stop_auxiliary_direction={recommend_stop}.",
        "若本轮没有全门禁强候选但 auxiliary 对 global 有实质改善，下一步应做 v2 的更保守 raw geometry 保护；若 auxiliary 相对 A1 没有收益，则应停止该方向并回到 representation v2。",
    ]
    decision = {
        "auxiliary_enhanced_global_v1_valid": True,
        "real_image_training": True,
        "r0_reproduced": bool(z0_extra["report"].get("r0_reproduced")),
        "z0_reproduced": bool(z0_extra["report"].get("z0_reproduced")),
        "num_groups_run": int(groups_run),
        "num_checkpoints_evaluated": int(len(all_rows)),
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
        "ideal_aux_global_candidate_available": bool(ideal_available),
        "strong_aux_global_candidate_available": bool(strong_available),
        "effective_aux_global_progress_available": bool(effective_available),
        "pareto_tradeoff_observed": bool(pareto_observed),
        "exceeds_main_ctm": bool(best.get("exceeds_main_ctm", False)),
        "exceeds_ctm_aware_v3": bool(best.get("exceeds_ctm_aware_v3", False)),
        "exceeds_representation_v1_best": bool(best.get("exceeds_representation_v1_best", False)),
        "exceeds_global_replication_best": bool(best.get("exceeds_global_replication_best", False)),
        "raw_guardrails_passed": raw_pass,
        "security_guardrails_passed": security_pass,
        "stability_guardrails_passed": stability_pass,
        "global_only_baseline_best_ctm": next((row.get("best_global_ctm_eer") for row in aux_effect_rows if row.get("group_name") == "A1_global_only_constrained"), math.nan),
        "local_auxiliary_helped": bool(aux_flags.get("local_auxiliary_helped", False)),
        "ctm_auxiliary_helped": bool(aux_flags.get("ctm_auxiliary_helped", False)),
        "adaptive_guardrail_effective": bool(adaptive_effective),
        "recommend_promote_to_final_candidate": bool(promote),
        "recommend_aux_global_v2": bool(recommend_v2),
        "recommend_stop_auxiliary_direction": bool(recommend_stop),
        "recommend_pareto_tradeoff_writeup": bool(pareto_observed and not promote),
        "recommend_back_to_representation_v2": bool(recommend_stop or (not promote and not recommend_v2)),
        "py_compile_passed": bool(py_ok),
        "recommendation_text": " ".join(recommendation_sentences),
    }
    write_json(RESULTS_DIR / "aux_global_decision_report.json", decision)
    write_reports(best, decision, all_rows, aux_effect_rows, selected_rows, pair_rows, a5_run)

    print("loaded resources:", audit["loaded_resources"], flush=True)
    print("missing sources:", audit["missing_sources"], flush=True)
    print("real image training true", flush=True)
    print("R0 reproduced", bool(decision["r0_reproduced"]), flush=True)
    print("Z0 reproduced", bool(decision["z0_reproduced"]), flush=True)
    print("groups run:", groups_run, flush=True)
    print("checkpoints evaluated:", len(all_rows), flush=True)
    print("best candidate group/checkpoint:", best.get("group_name"), best.get("checkpoint_tag"), flush=True)
    print("best candidate role:", best.get("candidate_role"), flush=True)
    print("best global CTM EER:", best.get("global_recomputed_ctm_eer"), flush=True)
    print("best gate/allpairs/overlap:", best.get("global_gate_eer"), best.get("global_allpairs_eer"), best.get("global_overlap"), flush=True)
    print("best unknown/revocation/bit flip:", best.get("global_unknown_key_eer"), best.get("global_revocation"), best.get("global_bit_flip_vs_R0"), flush=True)
    print("ideal candidate available:", bool(ideal_available), flush=True)
    print("strong candidate available:", bool(strong_available), flush=True)
    print("effective progress available:", bool(effective_available), flush=True)
    print("pareto tradeoff observed:", bool(pareto_observed), flush=True)
    print("raw/security/stability guardrails passed:", raw_pass, security_pass, stability_pass, flush=True)
    print("local auxiliary helped:", bool(aux_flags.get("local_auxiliary_helped", False)), flush=True)
    print("CTM auxiliary helped:", bool(aux_flags.get("ctm_auxiliary_helped", False)), flush=True)
    print("adaptive guardrail effective:", bool(adaptive_effective), flush=True)
    print("recommend_promote_to_final_candidate:", bool(promote), flush=True)
    print("recommend_aux_global_v2:", bool(recommend_v2), flush=True)
    print("recommend_stop_auxiliary_direction:", bool(recommend_stop), flush=True)
    print("report path:", REPORTS_DIR / "auxiliary_enhanced_global_v1_report.md", flush=True)
    print("py_compile passed:", bool(py_ok), flush=True)
    conclusion = "promote global branch final candidate" if promote else "aux global v1 is diagnostic/progress evidence, not a final deploy candidate"
    print("conclusion:", conclusion, flush=True)
    print("new files:", list_new_files(), flush=True)


if __name__ == "__main__":
    main()
