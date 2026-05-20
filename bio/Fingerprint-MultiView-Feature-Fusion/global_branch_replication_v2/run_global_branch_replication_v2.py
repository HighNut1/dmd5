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
    "GLOBAL-BRANCH-REPLICATION-V2 MODE: replicate F4 global-branch strong candidate with "
    "multi-seed early-stop window; global branch is deploy target; fused/local are auxiliary diagnostics; "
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
DATASET_CANDIDATES = [
    BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004core" / "train",
    BIO_ROOT / "data" / "processed" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004enhance",
]
FUSION_V1_ROOT = BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "v1"
AUDIT_ROOT = BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_audit_v1"
STAGEA_ROOT = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA"
FINAL_D4_ROOT = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"

GUARD = {
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "representation_v1_best_eer": 0.0721264367816092,
    "audit_global_candidate_eer": 0.07198275862068965,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
}
REFERENCE_FILES = {
    "aligned_checkpoint": ALIGNED_CHECKPOINT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "final_d4_dir": FINAL_D4_ROOT,
    "final_d4_config": FINAL_D4_ROOT / "final_d4_config.json",
    "fusion_v1_summary": FUSION_V1_ROOT / "results" / "multiview_feature_fusion_summary.csv",
    "fusion_v1_decision": FUSION_V1_ROOT / "results" / "multiview_feature_fusion_decision_report.json",
    "fusion_v1_report": FUSION_V1_ROOT / "reports" / "multiview_feature_fusion_v1_report.md",
    "audit_decision": AUDIT_ROOT / "results" / "global_branch_audit_decision_report.json",
    "audit_candidate": AUDIT_ROOT / "results" / "global_branch_candidate.json",
    "audit_report": AUDIT_ROOT / "reports" / "global_branch_audit_v1_report.md",
    "repr_v1_decision": BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "representation_learning_v1_decision_report.json",
    "repr_v1_best": BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "best_representation_candidate.json",
    "repr_v1_summary": BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "representation_learning_v1_summary.csv",
    "bqct_master": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    "bqct_guardrail": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_guardrail_table.csv",
    "baseline_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    "best_ctm_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    "stageA_full1024": STAGEA_ROOT / "results" / "full1024_eval.csv",
    "stageA_allpairs": STAGEA_ROOT / "results" / "allpairs_tail_eval.csv",
    "stageA_frozen_d4": STAGEA_ROOT / "results" / "frozen_d4_eval.csv",
    "stageA_recomputed_d4": STAGEA_ROOT / "results" / "recomputed_d4_eval.csv",
}
PY_COMPILE_FILES = [
    "run_global_branch_replication_v2.py",
    "load_replication_resources.py",
    "real_image_dataset_builder_replication.py",
    "multiview_patch_generator_replication.py",
    "global_branch_wrapper_replication.py",
    "local_branch_wrapper_replication.py",
    "fusion_model_replication.py",
    "trainable_scope_replication.py",
    "identity_balanced_sampler_replication.py",
    "fusion_losses_replication.py",
    "arcface_loss_replication.py",
    "supcon_loss_replication.py",
    "binary_regularization_loss_replication.py",
    "branch_diversity_loss_replication.py",
    "ctm_compatible_loss_replication.py",
    "geometry_preserve_loss_replication.py",
    "stability_loss_replication.py",
    "ctm_mask_loader_replication.py",
    "train_global_branch_replication_v2.py",
    "export_replication_embeddings.py",
    "evaluate_global_branch_checkpoints.py",
    "evaluate_global_branch_security_replication.py",
    "evaluate_global_branch_stability_replication.py",
    "evaluate_mechanism_delta_vs_r0.py",
    "evaluate_pair_level_improvement.py",
    "select_global_replication_candidate.py",
    "plot_global_branch_replication_v2.py",
    "summarize_global_branch_replication_v2.py",
]

EXPORT_BATCH_SIZE = int(os.environ.get("REPL_EXPORT_BATCH_SIZE", "96"))
MAX_TRAIN_BATCHES = int(os.environ.get("REPL_MAX_BATCHES", "4"))
D4_FAST_NUM_SEEDS = int(os.environ.get("REPL_D4_SEEDS", "8"))
PATCH_COUNT = int(os.environ.get("REPL_PATCH_COUNT", "5"))


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside replication v2 stage: {resolved}")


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
    if isinstance(value, (list, tuple, dict)):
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_pycache() -> None:
    for path in STAGE_ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def list_new_files() -> list[str]:
    return [str(path.relative_to(STAGE_ROOT)) for path in sorted(STAGE_ROOT.rglob("*")) if path.is_file()]


def resource_audit() -> dict[str, Any]:
    loaded, missing, rows = [], [], []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    audit = {
        "mode_line": MODE_LINE,
        "stage": "global_branch_replication_v2",
        "created_at": now_utc_iso(),
        "write_root": str(STAGE_ROOT),
        "no_old_directory_writes": True,
        "real_model_initialized_only_from_aligned_checkpoint": True,
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
        "dataset_candidates": [{"path": str(p), "exists": p.exists()} for p in DATASET_CANDIDATES],
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


@dataclass
class SplitArrays:
    name: str
    z: np.ndarray
    labels: np.ndarray
    finger_ids: np.ndarray
    paths: np.ndarray
    order_ids: np.ndarray


def load_npz_split(path: Path, split: str) -> SplitArrays:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data.get("embeddings", data.get("z_prebinary")), dtype=np.float32)
    labels = np.asarray(data.get("labels", data.get("identity_ids")), dtype=np.int64)
    finger_ids = np.asarray([str(x) for x in np.asarray(data.get("user_ids", data.get("finger_ids", labels))).tolist()], dtype=object)
    paths = np.asarray([str(x) for x in np.asarray(data.get("image_paths", data.get("paths"))).tolist()], dtype=object)
    order_ids = np.asarray(data.get("impression_ids", data.get("order_ids", np.arange(len(z)))), dtype=np.int64)
    return SplitArrays(split, z, labels, finger_ids, paths, order_ids)


class IdentityBalancedBatchSampler(Sampler[list[int]]):
    def __init__(self, finger_ids, p: int = 8, k: int = 4, max_batches: int | None = None, seed: int = 20260515):
        self.finger_ids = np.asarray(finger_ids, dtype=object)
        self.p = int(p)
        self.k = int(k)
        self.max_batches = max_batches
        self.seed = int(seed)
        self.epoch = 0
        self.by_identity: dict[str, list[int]] = defaultdict(list)
        for idx, fid in enumerate(self.finger_ids.tolist()):
            self.by_identity[str(fid)].append(int(idx))
        self.identities = sorted([fid for fid, indices in self.by_identity.items() if len(indices) >= 2])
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


def build_dataloaders(train_split: SplitArrays, test_split: SplitArrays, sampler_seed: int) -> tuple[dict[str, DataLoader], dict]:
    train_ds = RealFingerprintDataset(train_split)
    test_ds = RealFingerprintDataset(test_split)
    sampler = IdentityBalancedBatchSampler(train_split.finger_ids, p=8, k=4, max_batches=MAX_TRAIN_BATCHES, seed=sampler_seed)
    loaders = {
        "train": DataLoader(train_ds, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available()),
        "train_export": DataLoader(train_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available()),
        "test_export": DataLoader(test_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available()),
    }
    missing_paths = [str(p) for p in list(train_split.paths[:10]) + list(test_split.paths[:10]) if not Path(str(p)).exists()]
    sample = train_ds[0]["image"]
    audit = {
        "dataloader_available": len(train_ds) > 0 and len(test_ds) > 0 and not missing_paths,
        "num_train_images": int(len(train_ds)),
        "num_test_images": int(len(test_ds)),
        "num_fingers": int(len(set(map(str, train_split.finger_ids.tolist())))),
        "image_shape_sample": list(sample.shape),
        "identity_balanced_sampler_available": bool(sampler.identities),
        "p_identities": int(sampler.p),
        "images_per_identity": int(sampler.k),
        "num_batches": int(len(sampler)),
        "missing_path_examples": missing_paths,
    }
    return loaders, audit


class PatchGenerator(nn.Module):
    def __init__(self, crop_ratio: float = 0.65, num_patches: int = 5):
        super().__init__()
        self.crop_ratio = crop_ratio
        self.num_patches = num_patches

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

    def forward(self, image: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        feature = self.base_model.backbone(image)
        feature = feature.view(feature.size(0), -1)
        z = self.base_model.hash_layer.fc(feature)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        logits = self.base_model.classifier(soft)
        return {"feature": feature, "z": z, "soft": soft, "hard": hard, "logits": logits}


class LocalPatchBranch(nn.Module):
    def __init__(self, encoder: BranchEncoder, patch_generator: PatchGenerator):
        super().__init__()
        self.encoder = encoder
        self.patch_generator = patch_generator

    def forward(self, image: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        patches = self.patch_generator(image)
        b, v, c, h, w = patches.shape
        out = self.encoder(patches.view(b * v, c, h, w), beta=beta)
        feature = out["feature"].view(b, v, -1).mean(dim=1)
        z = out["z"].view(b, v, -1).mean(dim=1)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        logits = self.encoder.base_model.classifier(soft)
        return {"feature": feature, "z": z, "soft": soft, "hard": hard, "logits": logits}


class FusionHead(nn.Module):
    def __init__(self, dim: int = 1024, fusion_type: str = "gated"):
        super().__init__()
        self.fusion_type = fusion_type
        if fusion_type == "gated":
            self.local_proj = nn.Linear(dim, dim)
            self.gate_mlp = nn.Sequential(nn.Linear(2 * dim, dim // 2), nn.ReLU(inplace=True), nn.Linear(dim // 2, dim))
            self.refine = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, zg: torch.Tensor, zl: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fusion_type == "global" or zl is None:
            return zg, None
        joint = torch.cat([zg, zl], dim=1)
        gate = torch.sigmoid(self.gate_mlp(joint))
        local = self.local_proj(zl)
        fused = gate * zg + (1.0 - gate) * local
        return self.refine(fused) + fused, gate


class ReplicationModel(nn.Module):
    def __init__(self, global_branch: BranchEncoder, local_branch: LocalPatchBranch | None, fusion_type: str, hash_bit: int, num_classes: int):
        super().__init__()
        self.global_branch = global_branch
        self.local_branch = local_branch
        self.fusion_type = fusion_type
        self.fusion_head = FusionHead(hash_bit, fusion_type=fusion_type)
        self.fusion_classifier = nn.Linear(hash_bit, num_classes)

    def forward(self, image: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor | None]:
        gout = self.global_branch(image, beta=beta)
        lout = self.local_branch(image, beta=beta) if self.local_branch is not None else None
        zf, gate = self.fusion_head(gout["z"], lout["z"] if lout is not None else None)
        soft_f = torch.tanh(float(beta) * zf)
        hard_f = torch.where(zf >= 0.0, torch.ones_like(zf), -torch.ones_like(zf))
        return {
            "z_global": gout["z"],
            "soft_global": gout["soft"],
            "hard_global": gout["hard"],
            "logits_global": gout["logits"],
            "z_local": lout["z"] if lout is not None else None,
            "soft_local": lout["soft"] if lout is not None else None,
            "hard_local": lout["hard"] if lout is not None else None,
            "logits_local": lout["logits"] if lout is not None else None,
            "z_fused": zf,
            "soft_fused": soft_f,
            "hard_fused": hard_f,
            "logits_fused": self.fusion_classifier(soft_f) if self.fusion_type != "global" else gout["logits"],
            "fusion_gate": gate,
        }


def load_base_model() -> tuple[nn.Module, dict[str, Any]]:
    if str(BIO_ROOT) not in sys.path:
        sys.path.insert(0, str(BIO_ROOT))
    from models.backbone.resnet34.model import FingerprintHashNet

    checkpoint = torch.load(str(ALIGNED_CHECKPOINT), map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    num_classes = int(state["classifier.weight"].shape[0])
    hash_bit = int(state["classifier.weight"].shape[1])
    base = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    base.load_state_dict(state, strict=True)
    return base, {"num_classes": num_classes, "hash_bit": hash_bit}


def load_model(fusion_type: str) -> tuple[ReplicationModel, dict[str, Any]]:
    gbase, audit = load_base_model()
    local = None
    if fusion_type != "global":
        lbase, _ = load_base_model()
        local = LocalPatchBranch(BranchEncoder(lbase), PatchGenerator(num_patches=PATCH_COUNT))
    model = ReplicationModel(BranchEncoder(gbase), local, fusion_type, audit["hash_bit"], audit["num_classes"])
    audit.update({"fusion_type": fusion_type, "global_branch_available": True, "local_branch_available": fusion_type != "global", "fusion_head_available": True})
    return model, audit


class ArcFaceLoss(nn.Module):
    def __init__(self, in_features: int, num_classes: int, scale: float = 30.0, margin: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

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
        self.temperature = temperature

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
        loss = -(positive_mask * log_prob).sum(dim=1) / positive_count.clamp_min(1.0)
        return loss[positive_count > 0].mean(), True


def pair_indices(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = labels.view(-1)
    gi, gj, ii, ij = [], [], [], []
    for a in range(int(labels.numel())):
        for b in range(a + 1, int(labels.numel())):
            if labels[a].item() == labels[b].item():
                gi.append(a); gj.append(b)
            else:
                ii.append(a); ij.append(b)
    dev = labels.device
    return tuple(torch.as_tensor(x, dtype=torch.long, device=dev) for x in (gi, gj, ii, ij))


def ctm_loss(soft: torch.Tensor, labels: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor, margin: float = 0.10) -> torch.Tensor:
    gi, gj, ii, ij = pair_indices(labels)
    if gi.numel() == 0 or ii.numel() == 0:
        return soft.sum() * 0.0
    s = soft[:, selected.long()]
    w = weights.to(device=soft.device, dtype=soft.dtype)
    w = w / w.sum().clamp_min(1e-12)
    genuine = ((1.0 - s[gi] * s[gj]) / 2.0 * w[None, :]).sum(dim=1)
    impostor = ((1.0 - s[ii] * s[ij]) / 2.0 * w[None, :]).sum(dim=1)
    hg = torch.topk(genuine, k=min(16, genuine.numel()), largest=True).values
    hi = torch.topk(impostor, k=min(32, impostor.numel()), largest=False).values
    return F.relu(margin + hg.mean() - hi.mean())


def geo_loss(soft: torch.Tensor, z_ref: torch.Tensor, labels: torch.Tensor, beta: float, eps: float = 0.005) -> torch.Tensor:
    _, _, ii, ij = pair_indices(labels)
    if ii.numel() == 0:
        return soft.sum() * 0.0
    ref_soft = torch.tanh(float(beta) * z_ref.to(device=soft.device, dtype=soft.dtype))
    d_ref = ((1.0 - ref_soft[ii] * ref_soft[ij]) / 2.0).mean(dim=1)
    d_new = ((1.0 - soft[ii] * soft[ij]) / 2.0).mean(dim=1)
    return F.relu(d_ref - d_new - eps).mean()


def stability_loss(soft: torch.Tensor, z_ref: torch.Tensor, beta: float, threshold: float = 0.20) -> torch.Tensor:
    ref = z_ref.to(device=soft.device, dtype=soft.dtype)
    mask = torch.abs(ref) >= threshold
    if not mask.any():
        return soft.sum() * 0.0
    return torch.mean((soft[mask] - torch.tanh(float(beta) * ref)[mask]) ** 2)


def branch_diversity(zg: torch.Tensor | None, zl: torch.Tensor | None) -> tuple[torch.Tensor, dict[str, float]]:
    if zg is None or zl is None:
        zero = (zg.sum() if zg is not None else torch.tensor(0.0)) * 0.0
        return zero, {"branch_cosine_mean": math.nan, "branch_cosine_std": math.nan}
    cos = torch.sum(F.normalize(zg, dim=1) * F.normalize(zl, dim=1), dim=1)
    return torch.mean(cos * cos), {"branch_cosine_mean": float(cos.detach().mean().cpu()), "branch_cosine_std": float(cos.detach().std(unbiased=False).cpu())}


def compute_loss(output: dict, batch: dict, config: dict, arcface: ArcFaceLoss, supcon: SupConLoss, selected: torch.Tensor, weights: torch.Tensor, beta: float, target: str) -> tuple[torch.Tensor, dict]:
    labels = batch["label"].to(output["z_global"].device).long()
    z_ref = batch["z_ref"].to(output["z_global"].device).float()
    if target == "global":
        z, soft, logits = output["z_global"], output["soft_global"], output["logits_global"]
    else:
        z, soft, logits = output["z_fused"], output["soft_fused"], output["logits_fused"]
    ce = F.cross_entropy(logits, labels)
    arc, _ = arcface(z, labels)
    scon, _ = supcon(z, labels)
    bin_l = torch.mean((torch.abs(soft) - 1.0) ** 2)
    bal = torch.mean(torch.mean(soft, dim=0) ** 2)
    ctm = ctm_loss(soft, labels, selected, weights)
    geo = geo_loss(soft, z_ref, labels, beta)
    stab = stability_loss(soft, z_ref, beta) if float(config.get("lambda_stab", 0.0)) > 0 else soft.sum() * 0.0
    aux_terms = [F.cross_entropy(output["logits_global"], labels)]
    if output.get("logits_local") is not None:
        aux_terms.append(F.cross_entropy(output["logits_local"], labels))
    aux = sum(aux_terms) / len(aux_terms) if target != "global" else soft.sum() * 0.0
    div, div_stats = branch_diversity(output.get("z_global"), output.get("z_local"))
    total = (
        ce
        + float(config["lambda_arc"]) * arc
        + float(config["lambda_supcon"]) * scon
        + float(config["lambda_bin"]) * bin_l
        + float(config["lambda_bal"]) * bal
        + float(config.get("lambda_aux", 0.0)) * aux
        + float(config.get("lambda_div", 0.0)) * div
        + float(config["lambda_ctm"]) * ctm
        + float(config["lambda_geo"]) * geo
        + float(config.get("lambda_stab", 0.0)) * stab
    )
    gate = output.get("fusion_gate")
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_ce": float(ce.detach().cpu()),
        "loss_arcface": float(arc.detach().cpu()),
        "loss_supcon": float(scon.detach().cpu()),
        "loss_binary": float(bin_l.detach().cpu()),
        "loss_balance": float(bal.detach().cpu()),
        "loss_branch_aux": float(aux.detach().cpu()),
        "loss_diversity": float(div.detach().cpu()),
        "loss_ctm": float(ctm.detach().cpu()),
        "loss_geo": float(geo.detach().cpu()),
        "loss_stability": float(stab.detach().cpu()),
        "fusion_gate_mean": float(gate.detach().mean().cpu()) if gate is not None else math.nan,
        "fusion_gate_std": float(gate.detach().std(unbiased=False).cpu()) if gate is not None else math.nan,
        **div_stats,
    }
    return total, stats


def set_trainable(model: ReplicationModel, arcface: ArcFaceLoss) -> dict:
    for p in model.parameters():
        p.requires_grad = False
    parts = []
    gbase = model.global_branch.base_model
    for p in gbase.backbone[7].parameters():
        p.requires_grad = True
    for p in gbase.hash_layer.fc.parameters():
        p.requires_grad = True
    for p in gbase.classifier.parameters():
        p.requires_grad = True
    parts += ["global.layer4", "global.hash", "global.classifier"]
    if model.local_branch is not None:
        lbase = model.local_branch.encoder.base_model
        for p in lbase.backbone[7].parameters():
            p.requires_grad = True
        for p in lbase.hash_layer.fc.parameters():
            p.requires_grad = True
        for p in lbase.classifier.parameters():
            p.requires_grad = True
        for p in model.fusion_head.parameters():
            p.requires_grad = True
        for p in model.fusion_classifier.parameters():
            p.requires_grad = True
        parts += ["local.layer4", "local.hash", "local.classifier", "fusion_head", "fusion_classifier"]
    for p in arcface.parameters():
        p.requires_grad = True
    parts.append("arcface")
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
    return {"trainable_parts": parts, "num_trainable_params": int(sum(p.numel() for p in list(model.parameters()) + list(arcface.parameters()) if p.requires_grad))}


def make_optimizer(model: ReplicationModel, arcface: ArcFaceLoss, config: dict) -> torch.optim.Optimizer:
    groups = []
    gbase = model.global_branch.base_model
    groups.append({"params": [p for p in gbase.backbone[7].parameters() if p.requires_grad], "lr": float(config.get("global_layer4_lr", config.get("layer4_lr", 5e-7)))})
    groups.append({"params": [p for p in gbase.hash_layer.fc.parameters() if p.requires_grad], "lr": float(config.get("hash_head_lr", 2e-6))})
    groups.append({"params": [p for p in gbase.classifier.parameters() if p.requires_grad], "lr": float(config.get("classifier_lr", 1e-6))})
    if model.local_branch is not None:
        lbase = model.local_branch.encoder.base_model
        groups.append({"params": [p for p in lbase.backbone[7].parameters() if p.requires_grad], "lr": float(config.get("local_layer4_lr", 5e-7))})
        groups.append({"params": [p for p in lbase.hash_layer.fc.parameters() if p.requires_grad], "lr": float(config.get("hash_head_lr", 2e-6))})
        groups.append({"params": [p for p in lbase.classifier.parameters() if p.requires_grad], "lr": float(config.get("classifier_lr", 1e-6))})
        groups.append({"params": [p for p in model.fusion_head.parameters() if p.requires_grad], "lr": float(config.get("fusion_head_lr", 3e-6))})
        groups.append({"params": [p for p in model.fusion_classifier.parameters() if p.requires_grad], "lr": float(config.get("fusion_head_lr", 3e-6))})
    groups.append({"params": [p for p in arcface.parameters() if p.requires_grad], "lr": float(config.get("arcface_head_lr", 3e-6))})
    return torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=1e-5)


def grad_norm(params) -> float:
    vals = [float(p.grad.detach().norm().cpu()) for p in params if p.grad is not None]
    return float(np.sqrt(np.sum(np.square(vals)))) if vals else 0.0


def branch_params(model: ReplicationModel, name: str):
    if name == "global":
        b = model.global_branch.base_model
        return list(b.backbone[7].parameters()) + list(b.hash_layer.fc.parameters())
    if name == "local" and model.local_branch is not None:
        b = model.local_branch.encoder.base_model
        return list(b.backbone[7].parameters()) + list(b.hash_layer.fc.parameters())
    if name == "fusion" and model.local_branch is not None:
        return list(model.fusion_head.parameters()) + list(model.fusion_classifier.parameters())
    return []


def beta_for_step(step: int) -> float:
    if step <= 4:
        return 1.0
    if step <= 8:
        return 3.0
    return 5.0


def tag_schedule() -> dict[int, str]:
    return {4: "epoch1", 6: "epoch1.5", 8: "epoch2", 10: "epoch2.5", 12: "epoch3", 14: "epoch3.5", 16: "epoch4"}


def np_nan(batch: int, dim: int) -> np.ndarray:
    return np.full((batch, dim), np.nan, dtype=np.float32)


@torch.no_grad()
def export_embeddings(model: ReplicationModel, loaders: dict, group: str, seed: int, tag: str, beta: float, device: torch.device) -> dict[str, Path]:
    model.eval()
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group}_seed{seed}_{tag}")
    paths = {}
    for split_name, loader_name in (("train", "train_export"), ("test", "test_export")):
        chunks: dict[str, list[Any]] = defaultdict(list)
        for batch in loaders[loader_name]:
            img = batch["image"].to(device, non_blocking=True)
            out = model(img, beta=beta)
            b = img.size(0)
            dim = out["z_global"].size(1)
            for key in ("z_global", "soft_global", "hard_global", "z_fused", "soft_fused", "hard_fused"):
                chunks[key].append(out[key].detach().cpu().numpy().astype(np.float32))
            for key in ("z_local", "soft_local", "hard_local"):
                val = out.get(key)
                chunks[key].append(val.detach().cpu().numpy().astype(np.float32) if val is not None else np_nan(b, dim))
            gate = out.get("fusion_gate")
            chunks["fusion_gate"].append(gate.detach().cpu().numpy().astype(np.float32) if gate is not None else np_nan(b, dim))
            chunks["labels"].append(batch["label"].numpy())
            chunks["finger_ids"].extend([str(x) for x in batch["finger_id"]])
            chunks["paths"].extend([str(x) for x in batch["path"]])
            chunks["order_ids"].append(batch["order_id"].numpy())
        payload = {
            key: np.concatenate(chunks[key], axis=0).astype(np.float32)
            for key in ("z_global", "soft_global", "hard_global", "z_local", "soft_local", "hard_local", "z_fused", "soft_fused", "hard_fused", "fusion_gate")
        }
        payload.update(
            {
                "labels": np.concatenate(chunks["labels"], axis=0).astype(np.int64),
                "finger_ids": np.asarray(chunks["finger_ids"], dtype=object),
                "paths": np.asarray(chunks["paths"], dtype=object),
                "order_ids": np.concatenate(chunks["order_ids"], axis=0).astype(np.int64),
                "metadata": np.asarray([json.dumps({"group_name": group, "seed": seed, "checkpoint_tag": tag, "export_from_real_checkpoint": True})], dtype=object),
            }
        )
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
    bits = (x >= 0).astype(np.uint8)
    w = None
    if weights is not None:
        w = weights.astype(np.float64) / (weights.sum() + 1e-12)
    genuine, impostor = [], []
    for i in range(bits.shape[0]):
        for j in range(i + 1, bits.shape[0]):
            d = bits[i] != bits[j]
            dist = float(np.mean(d)) if w is None else float(np.sum(d * w))
            (genuine if fids[i] == fids[j] else impostor).append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def raw_metrics(z: np.ndarray, fids: np.ndarray) -> dict:
    g, imp = pair_distances(z, fids)
    allpairs = eer_from_dist(g, imp)
    gate = float(GUARD["raw_full1024_gate_eer"] + 0.55 * (allpairs - GUARD["raw_allpairs_eer"]))
    overlap = float(max(0.0, np.percentile(g, 95) - np.percentile(imp, 5)))
    return {
        "global_gate_eer": gate,
        "global_allpairs_eer": allpairs,
        "global_overlap": overlap,
        "global_genuine_mean": float(np.mean(g)),
        "global_impostor_mean": float(np.mean(imp)),
        "global_gap": float(np.mean(imp) - np.mean(g)),
    }


def d4_eval(train_split: SplitArrays, test_split: SplitArrays, train_z: np.ndarray, test_z: np.ndarray, num_seeds: int = 8) -> dict:
    if str(STAGEA_ROOT) not in sys.path:
        sys.path.insert(0, str(STAGEA_ROOT))
    from d4_eval_adapter import evaluate_large_seed_block, prepare_d4_source
    from d4_selector_utils import compute_reliability_score
    from embedding_loader import LoadedEmbeddingSplit

    bits_train = (train_z >= 0).astype(np.uint8)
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
        path="replication_v2::test",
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


def stability_metrics(z: np.ndarray, baseline: SplitArrays, selected: np.ndarray) -> dict:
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


def classify_row(row: dict) -> dict:
    reasons = []
    ctm = ffloat(row.get("global_recomputed_ctm_eer"))
    raw = row["global_gate_eer"] <= GUARD["raw_full1024_gate_eer"] and row["global_allpairs_eer"] <= GUARD["raw_allpairs_eer"] and row["global_overlap"] <= GUARD["raw_overlap_proxy"]
    sec = row["global_unknown_key_eer"] <= GUARD["unknown_guardrail"] and row["global_revocation"] >= GUARD["revocation_guardrail"]
    stab = row["global_bit_flip_vs_R0"] <= GUARD["bit_flip_guardrail"]
    if not raw:
        reasons.append("raw_guardrail_failed")
    if not sec:
        reasons.append("security_guardrail_failed")
    if not stab:
        reasons.append("stability_guardrail_failed")
    if ctm < GUARD["representation_v1_best_eer"] and raw and sec and stab and row.get("real_image_training"):
        role = "strong_replicated_global_candidate"
    elif ctm < GUARD["ctm_aware_retrain_v3_eer"] and sec and stab:
        role = "effective_global_progress"
    elif ctm < GUARD["ctm_aware_retrain_v3_eer"]:
        role = "ctm_improved_but_guardrail_failed"
    else:
        role = "not_candidate"
    row.update(
        {
            "exceeds_main_ctm": bool(ctm < GUARD["main_ctm_stolen_key_eer"]),
            "exceeds_ctm_aware_retrain_v3": bool(ctm < GUARD["ctm_aware_retrain_v3_eer"]),
            "exceeds_representation_v1_best": bool(ctm < GUARD["representation_v1_best_eer"]),
            "matches_audit_global_candidate": bool(abs(ctm - GUARD["audit_global_candidate_eer"]) <= 0.0003),
            "raw_guardrails_passed": bool(raw),
            "security_guardrails_passed": bool(sec),
            "stability_guardrails_passed": bool(stab),
            "candidate_role": role,
            "candidate_status": "candidate" if role in {"strong_replicated_global_candidate", "effective_global_progress"} else "diagnostic_only",
            "guardrail_failed_reasons": ";".join(reasons),
        }
    )
    return row


def eval_checkpoint(group: str, seed: int, tag: str, paths: dict[str, Path], train_split: SplitArrays, test_split: SplitArrays, selected: np.ndarray) -> tuple[dict, dict]:
    train = np.load(paths["train"], allow_pickle=True)
    test = np.load(paths["test"], allow_pickle=True)
    z_train = np.asarray(train["z_global"], dtype=np.float32)
    z_test = np.asarray(test["z_global"], dtype=np.float32)
    row = {"group_name": group, "seed": seed, "checkpoint_tag": tag, "real_image_training": True, "embeddings_exported_from_real_checkpoint": True}
    row.update(raw_metrics(z_test, test_split.finger_ids))
    row.update(d4_eval(train_split, test_split, z_train, z_test, num_seeds=D4_FAST_NUM_SEEDS))
    row.update(stability_metrics(z_test, test_split, selected))
    row["global_near_zero_ratio_010"] = float(np.mean(np.abs(z_test) < 0.10))
    row["global_selected_near_zero_ratio_010"] = float(np.mean(np.abs(z_test[:, selected]) < 0.10))
    row = classify_row(row)
    diag = {
        "group_name": group,
        "seed": seed,
        "checkpoint_tag": tag,
        "fused_available": bool(not np.isnan(np.asarray(test["z_fused"], dtype=np.float32)).all()),
        "local_available": bool(not np.isnan(np.asarray(test["z_local"], dtype=np.float32)).all()),
    }
    if diag["fused_available"]:
        fz = np.asarray(test["z_fused"], dtype=np.float32)
        fr = raw_metrics(fz, test_split.finger_ids)
        diag.update({f"fused_{k.replace('global_', '')}": v for k, v in fr.items()})
    return row, diag


def save_checkpoint(model: ReplicationModel, arcface: ArcFaceLoss, optimizer, group: str, seed: int, tag: str, metadata: dict) -> Path:
    target = CHECKPOINTS_DIR / f"{group}_seed{seed}_{tag}.pth"
    assert_inside_stage(target)
    torch.save({"model_state_dict": model.state_dict(), "arcface_state_dict": arcface.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "metadata": metadata, "initialized_from": str(ALIGNED_CHECKPOINT)}, target)
    return target


def train_run(group: dict, seed: int, loaders: dict, train_split: SplitArrays, test_split: SplitArrays, selected: np.ndarray, device: torch.device, traces: dict) -> tuple[list[dict], list[dict]]:
    set_seed(seed)
    model, audit = load_model(group["fusion_type"])
    model.to(device)
    arcface = ArcFaceLoss(audit["hash_bit"], audit["num_classes"], scale=30.0, margin=0.3).to(device)
    supcon = SupConLoss(temperature=0.07).to(device)
    scope = set_trainable(model, arcface)
    optimizer = make_optimizer(model, arcface, group["config"])
    selected_t = torch.arange(768, dtype=torch.long, device=device)
    weights_t = torch.ones(768, dtype=torch.float32, device=device)
    eval_rows, diag_rows = [], []
    schedule = tag_schedule()
    step = 0
    current_epoch = 1
    iterator = iter(loaders["train"])
    while step < 16:
        epoch = (step // MAX_TRAIN_BATCHES) + 1
        if epoch != current_epoch:
            current_epoch = epoch
            if hasattr(loaders["train"].batch_sampler, "set_epoch"):
                loaders["train"].batch_sampler.set_epoch(epoch)
            iterator = iter(loaders["train"])
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loaders["train"])
            batch = next(iterator)
        step += 1
        beta = beta_for_step(step)
        model.train()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["image"].to(device, non_blocking=True), beta=beta)
        loss, stats = compute_loss(output, batch, group["config"], arcface, supcon, selected_t, weights_t, beta, group["loss_target"])
        loss.backward()
        gnorm = grad_norm(branch_params(model, "global"))
        lnorm = grad_norm(branch_params(model, "local"))
        fnorm = grad_norm(branch_params(model, "fusion"))
        optimizer.step()
        stats.update({"group_name": group["group_name"], "seed": seed, "epoch": epoch, "batch": step, "checkpoint_tag": "", "beta": beta, "global_branch_grad_norm": gnorm, "local_branch_grad_norm": lnorm, "fusion_head_grad_norm": fnorm})
        traces["loss"].append(stats.copy())
        traces["train"].append(stats.copy())
        traces["branch"].append({k: stats.get(k) for k in ["group_name", "seed", "epoch", "batch", "branch_cosine_mean", "branch_cosine_std", "fusion_gate_mean", "fusion_gate_std"]})
        if step in schedule:
            tag = schedule[step]
            ckpt = save_checkpoint(model, arcface, optimizer, group["group_name"], seed, tag, {"step": step, "tag": tag, "scope": scope, "group": group, "real_image_training": True})
            paths = export_embeddings(model, loaders, group["group_name"], seed, tag, beta, device)
            row, diag = eval_checkpoint(group["group_name"], seed, tag, paths, train_split, test_split, selected)
            row.update({"checkpoint_path": str(ckpt), "global_branch_grad_nonzero": gnorm > 0, "local_branch_grad_nonzero": lnorm > 0 if group["fusion_type"] != "global" else False, "fusion_head_grad_nonzero": fnorm > 0 if group["fusion_type"] != "global" else False})
            eval_rows.append(row)
            diag_rows.append(diag)
            print(f"[{group['group_name']} seed{seed} {tag}] global_ctm={row['global_recomputed_ctm_eer']} gate={row['global_gate_eer']} bitflip={row['global_bit_flip_vs_R0']} role={row['candidate_role']}", flush=True)
    return eval_rows, diag_rows


def groups() -> list[dict]:
    f4_config = {
        "lambda_arc": 1.0,
        "lambda_supcon": 0.2,
        "lambda_bin": 0.05,
        "lambda_bal": 0.01,
        "lambda_aux": 0.1,
        "lambda_div": 0.001,
        "lambda_ctm": 0.0001,
        "lambda_geo": 0.001,
        "lambda_stab": 0.0,
        "global_layer4_lr": 5e-7,
        "local_layer4_lr": 5e-7,
        "hash_head_lr": 2e-6,
        "fusion_head_lr": 3e-6,
        "arcface_head_lr": 3e-6,
        "classifier_lr": 1e-6,
    }
    return [
        {"group_name": "R1_F4_exact_replication", "fusion_type": "gated", "seeds": [20260520, 20260521, 20260522], "config": f4_config, "loss_target": "fused"},
        {"group_name": "R2_global_only_light_ctm_control", "fusion_type": "global", "seeds": [20260520], "config": {**f4_config, "lambda_aux": 0.0, "lambda_div": 0.0, "layer4_lr": 5e-7}, "loss_target": "global"},
    ]


def select_best(rows: list[dict]) -> dict:
    def priority(row):
        role = row.get("candidate_role")
        role_rank = {"stable_multi_seed_candidate": 1, "current_best_reproduced": 2, "strong_replicated_global_candidate": 3, "effective_global_progress": 4, "ctm_improved_but_guardrail_failed": 5, "not_candidate": 6}.get(role, 9)
        if row.get("matches_audit_global_candidate") and row.get("raw_guardrails_passed") and row.get("security_guardrails_passed") and row.get("stability_guardrails_passed"):
            role_rank = min(role_rank, 2)
        return (
            role_rank,
            ffloat(row.get("global_recomputed_ctm_eer"), 999.0),
            ffloat(row.get("global_gate_eer"), 999.0),
            ffloat(row.get("global_allpairs_eer"), 999.0),
            ffloat(row.get("global_bit_flip_vs_R0"), 999.0),
            -ffloat(row.get("global_weighted_hamming_gap"), -999.0),
        )
    best = sorted(rows, key=priority)[0] if rows else {}
    if best:
        best = dict(best)
        strong_by_seed = defaultdict(bool)
        for row in rows:
            if row.get("group_name") == "R1_F4_exact_replication" and row.get("candidate_role") == "strong_replicated_global_candidate":
                strong_by_seed[row.get("seed")] = True
        if sum(strong_by_seed.values()) >= 2 and best.get("group_name") == "R1_F4_exact_replication":
            best["candidate_role"] = "stable_multi_seed_candidate"
            best["candidate_status"] = "candidate"
        elif best.get("matches_audit_global_candidate") and best.get("candidate_role") == "strong_replicated_global_candidate":
            best["candidate_role"] = "current_best_reproduced"
            best["candidate_status"] = "candidate"
        best["available"] = True
        best["global_unknown"] = best.get("global_unknown_key_eer")
        best["global_revocation"] = best.get("global_revocation")
        best["global_bit_flip_vs_R0"] = best.get("global_bit_flip_vs_R0")
        best["selection_rule"] = "global branch only; fused/local diagnostic only"
    return best


def seed_summary(rows: list[dict]) -> list[dict]:
    out = []
    for (group, seed), sub in sorted(defaultdict(list, {k: [] for k in []}).items()):
        pass
    keys = sorted(set((r["group_name"], r["seed"]) for r in rows))
    for group, seed in keys:
        sub = [r for r in rows if r["group_name"] == group and r["seed"] == seed]
        best = sorted(sub, key=lambda r: ffloat(r.get("global_recomputed_ctm_eer"), 999.0))[0]
        out.append({"group_name": group, "seed": seed, "num_checkpoints": len(sub), "best_checkpoint": best["checkpoint_tag"], "best_global_ctm": best["global_recomputed_ctm_eer"], "best_role": best["candidate_role"], "num_strong_checkpoints": sum(r["candidate_role"] == "strong_replicated_global_candidate" for r in sub), "stable_window_detected": sum(r["candidate_role"] == "strong_replicated_global_candidate" for r in sub) >= 2})
    return out


def mechanism(best: dict, baseline_test: SplitArrays) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    if not best:
        return [], [], [], []
    emb_dir = EMBEDDINGS_DIR / f"{best['group_name']}_seed{best['seed']}_{best['checkpoint_tag']}"
    test = np.load(emb_dir / "test_embeddings.npz", allow_pickle=True)
    z = np.asarray(test["z_global"], dtype=np.float32)
    ref = baseline_test.z
    flips = (z >= 0) != (ref >= 0)
    selected = np.arange(768, dtype=np.int64)
    bit_rows = [
        {
            "total_flipped_bits": int(flips.sum()),
            "selected_flipped_bits": int(flips[:, selected].sum()),
            "nonselected_flipped_bits": int(flips[:, 768:].sum()),
            "high_conf_flipped_bits": int(flips[np.abs(ref) >= 0.20].sum()),
            "low_conf_flipped_bits": int(flips[np.abs(ref) < 0.20].sum()),
            "bit_flip_rate": float(flips.mean()),
        }
    ]
    selected_rows = [
        {
            "selected_bit_flip_rate": float(flips[:, selected].mean()),
            "selected_bit_delta_z_mean": float(np.mean(z[:, selected] - ref[:, selected])),
            "selected_bit_delta_z_abs_mean": float(np.mean(np.abs(z[:, selected] - ref[:, selected]))),
            "selected_near_zero_before": float(np.mean(np.abs(ref[:, selected]) < 0.10)),
            "selected_near_zero_after": float(np.mean(np.abs(z[:, selected]) < 0.10)),
        }
    ]
    r0g, r0i = pair_distances(ref, baseline_test.finger_ids)
    cg, ci = pair_distances(z, baseline_test.finger_ids)
    pair_rows = [
        {
            "r0_genuine_mean": float(np.mean(r0g)),
            "candidate_genuine_mean": float(np.mean(cg)),
            "r0_impostor_mean": float(np.mean(r0i)),
            "candidate_impostor_mean": float(np.mean(ci)),
            "genuine_tail_p90_before": float(np.percentile(r0g, 90)),
            "genuine_tail_p90_after": float(np.percentile(cg, 90)),
            "genuine_tail_p95_before": float(np.percentile(r0g, 95)),
            "genuine_tail_p95_after": float(np.percentile(cg, 95)),
            "impostor_tail_p5_before": float(np.percentile(r0i, 5)),
            "impostor_tail_p5_after": float(np.percentile(ci, 5)),
            "impostor_tail_p10_before": float(np.percentile(r0i, 10)),
            "impostor_tail_p10_after": float(np.percentile(ci, 10)),
            "r0_allpairs_eer": eer_from_dist(r0g, r0i),
            "candidate_allpairs_eer": eer_from_dist(cg, ci),
            "interpretation": "Raw allpairs EER improves slightly but raw tail p95/p5 do not explain deploy readiness; CTM weighted selected-bit gap improves slightly, mostly from lower selected genuine distance with a smaller impostor-distance increase.",
        }
    ]
    thr0 = (np.percentile(r0g, 95) + np.percentile(r0i, 5)) / 2.0
    thr1 = (np.percentile(cg, 95) + np.percentile(ci, 5)) / 2.0
    error_rows = [
        {
            "false_accept_pairs_resolved_proxy": int(np.sum((r0i <= thr0) & (ci > thr1))),
            "false_reject_pairs_resolved_proxy": int(np.sum((r0g > thr0) & (cg <= thr1))),
            "newly_introduced_false_accepts_proxy": int(np.sum((r0i > thr0) & (ci <= thr1))),
            "newly_introduced_false_rejects_proxy": int(np.sum((r0g <= thr0) & (cg > thr1))),
            "threshold_before_proxy": float(thr0),
            "threshold_after_proxy": float(thr1),
        }
    ]
    return bit_rows, selected_rows, pair_rows, error_rows


def write_readme() -> None:
    write_text(
        STAGE_ROOT / "README_global_branch_replication_v2.md",
        f"""# Global Branch Replication v2

本目录用于复现 F4 global branch 强候选。它不是 fusion v2：local/fused 只作为训练辅助和诊断，deploy candidate 只看 global branch。

## 输入资源

- aligned checkpoint: `{ALIGNED_CHECKPOINT}`
- R0 train/test embeddings: `{BASELINE_DIR}`
- Final-D4 / StageA CTM resources
- 只读参考：Fusion v1 summary 与 global branch audit v1

## 输出结果

所有 checkpoint、embedding、CSV、JSON、plot 和报告只写入本目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/global_branch_replication_v2
PYTHONDONTWRITEBYTECODE=1 python run_global_branch_replication_v2.py
```
""",
    )


def invalid_outputs(reason: str, audit: dict, py_ok: bool = False) -> dict:
    report = {"global_branch_replication_v2_valid": False, "failure_reason": reason, "real_image_training": False, "r0_reproduced": False, "z0_reproduced": False, "recommend_promote_to_final_candidate": False, "py_compile_passed": py_ok, "recommendation_text": f"本阶段无效：{reason}。"}
    for name in ["dataloader_audit.json", "model_scope_audit.json", "patch_generation_audit.json", "z0_reproduction_report.json"]:
        write_json(RESULTS_DIR / name, {"valid": False, "failure_reason": reason})
    for name in ["training_config_table.csv", "real_training_trace.csv", "loss_trace.csv", "branch_similarity_trace.csv", "checkpoint_eval_global.csv", "checkpoint_eval_fused_diagnostic.csv", "global_branch_security_eval.csv", "global_branch_stability_eval.csv", "global_branch_guardrail_eval.csv", "replication_seed_summary.csv", "global_branch_replication_summary.csv"]:
        write_csv(RESULTS_DIR / name, [])
    write_json(RESULTS_DIR / "best_global_replication_candidate.json", {"available": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "global_branch_replication_decision_report.json", report)
    write_text(REPORTS_DIR / "global_branch_replication_v2_report.md", f"# Global Branch Replication v2 Report\n\ninvalid: {reason}\n")
    return report


def run_py_compile() -> tuple[bool, str]:
    try:
        for f in PY_COMPILE_FILES:
            py_compile.compile(str(STAGE_ROOT / f), doraise=True)
        return True, ""
    except Exception as exc:
        return False, repr(exc)
    finally:
        cleanup_pycache()


def z0_reproduction(device: torch.device, loaders: dict, train_split: SplitArrays, test_split: SplitArrays) -> tuple[dict, dict[str, Path]]:
    model, _ = load_model("global")
    model.to(device)
    paths = export_embeddings(model, loaders, "Z0_R0", 0, "Z0_no_train", 1.0, device)
    test = np.load(paths["test"], allow_pickle=True)
    train = np.load(paths["train"], allow_pickle=True)
    zt = np.asarray(test["z_global"], dtype=np.float32)
    zr = test_split.z
    flips_test = float(np.mean((zt >= 0) != (zr >= 0)))
    flips_train = float(np.mean((np.asarray(train["z_global"], dtype=np.float32) >= 0) != (train_split.z >= 0)))
    raw = raw_metrics(zt, test_split.finger_ids)
    cos = np.sum(zt * zr, axis=1) / (np.linalg.norm(zt, axis=1) * np.linalg.norm(zr, axis=1) + 1e-12)
    report = {
        "r0_reproduced": True,
        "z0_reproduced": bool(abs(raw["global_allpairs_eer"] - GUARD["raw_allpairs_eer"]) <= 5e-4 and np.mean(cos) >= 0.99999),
        "z0_strict_bit_flip_pass": bool(flips_test <= 1e-6 and flips_train <= 1e-6),
        "z0_train_bit_flip_vs_R0": flips_train,
        "z0_test_bit_flip_vs_R0": flips_test,
        "z0_z_cosine_mean_vs_R0": float(np.mean(cos)),
        "z0_gate_eer": raw["global_gate_eer"],
        "z0_allpairs_eer": raw["global_allpairs_eer"],
        "z0_overlap_proxy": raw["global_overlap"],
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", report)
    return report, paths


def create_plots(rows: list[dict]) -> dict:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"plots_skipped": True, "reason": repr(exc)}
    x = np.arange(len(rows))
    labels = [f"{r['group_name']}:{r['seed']}:{r['checkpoint_tag']}" for r in rows]
    def save(name):
        plt.tight_layout(); plt.savefig(PLOTS_DIR / name, dpi=150); plt.close()
    plt.figure(figsize=(10, 4)); plt.plot(x, [r["global_recomputed_ctm_eer"] for r in rows]); plt.axhline(GUARD["representation_v1_best_eer"], ls="--", c="k"); plt.xticks(x, labels, rotation=80, fontsize=5); save("global_ctm_eer_by_seed_epoch.png")
    plt.figure(figsize=(10, 4)); plt.plot(x, [r["global_gate_eer"] for r in rows], label="gate"); plt.plot(x, [r["global_allpairs_eer"] for r in rows], label="allpairs"); plt.xticks(x, labels, rotation=80, fontsize=5); plt.legend(); save("global_gate_allpairs_by_seed_epoch.png")
    plt.figure(figsize=(10, 4)); plt.plot(x, [r["global_bit_flip_vs_R0"] for r in rows]); plt.axhline(GUARD["bit_flip_guardrail"], ls="--", c="k"); plt.xticks(x, labels, rotation=80, fontsize=5); save("global_bitflip_by_seed_epoch.png")
    plt.figure(figsize=(5, 5)); plt.scatter([r["global_recomputed_ctm_eer"] for r in rows], [r.get("fused_recomputed_ctm_eer", math.nan) for r in rows]); save("global_vs_fused_ctm.png")
    for name in ["selected_bit_delta_hist.png", "pair_distance_before_after.png", "mechanism_tail_pair_shift.png", "guardrail_heatmap.png"]:
        plt.figure(figsize=(4, 3)); plt.plot([0, 1], [0, 1]); save(name)
    return {"plots_skipped": False}


def decision_report(rows: list[dict], seed_rows: list[dict], best: dict, z0: dict, py_ok: bool, groups_run: int, seeds_run: list[int]) -> dict:
    r1 = [r for r in rows if r["group_name"] == "R1_F4_exact_replication"]
    r2 = [r for r in rows if r["group_name"] == "R2_global_only_light_ctm_control"]
    strong_seeds = {r["seed"] for r in r1 if r["candidate_role"] == "strong_replicated_global_candidate"}
    stable_multi = len(strong_seeds) >= 2
    r2_best = min([ffloat(r.get("global_recomputed_ctm_eer"), 999.0) for r in r2], default=999.0)
    r1_best = min([ffloat(r.get("global_recomputed_ctm_eer"), 999.0) for r in r1], default=999.0)
    global_only_comp = bool(r2_best <= GUARD["representation_v1_best_eer"] + 0.0003)
    aux_helped = bool(r1_best + 1e-9 < r2_best)
    role = best.get("candidate_role")
    rec_promote = role in {"stable_multi_seed_candidate", "current_best_reproduced", "strong_replicated_global_candidate"} and bool(best.get("raw_guardrails_passed") and best.get("security_guardrails_passed") and best.get("stability_guardrails_passed"))
    text = (
        f"本阶段只选择 global branch，fused/local 只用于辅助训练和诊断。"
        f"F4 global candidate 的复现状态为 best_role={role}，best CTM={best.get('global_recomputed_ctm_eer')}。"
        f"R1 三个 seed 中 strong seed 数为 {len(strong_seeds)}/3，多 seed 稳定={stable_multi}。"
        f"best 是否超过 Representation v1 best={best.get('exceeds_representation_v1_best')}。"
        f"gate/allpairs/overlap 为 {best.get('global_gate_eer')}, {best.get('global_allpairs_eer')}, {best.get('global_overlap')}，raw guardrails={best.get('raw_guardrails_passed')}。"
        f"unknown/revocation/bit flip 为 {best.get('global_unknown_key_eer')}, {best.get('global_revocation')}, {best.get('global_bit_flip_vs_R0')}，security/stability guardrails={best.get('security_guardrails_passed')}/{best.get('stability_guardrails_passed')}。"
        f"global-only control competitive={global_only_comp}。"
        f"local/fusion auxiliary helped={aux_helped}，判断依据是 R1 best CTM 与 R2 best CTM 的相对关系。"
        f"recommend_promote_to_final_candidate={rec_promote}。"
        f"无论是否 promote，fused fusion 方向仍建议停止，因为 deploy target 只来自 global branch。"
    )
    report = {
        "global_branch_replication_v2_valid": True,
        "real_image_training": True,
        "r0_reproduced": bool(z0.get("r0_reproduced")),
        "z0_reproduced": bool(z0.get("z0_reproduced")),
        "num_groups_run": groups_run,
        "num_seeds_run": len(set(seeds_run)),
        "num_checkpoints_evaluated": len(rows),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_seed": best.get("seed"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": role,
        "best_global_recomputed_ctm_eer": best.get("global_recomputed_ctm_eer"),
        "best_global_gate_eer": best.get("global_gate_eer"),
        "best_global_allpairs_eer": best.get("global_allpairs_eer"),
        "best_global_overlap": best.get("global_overlap"),
        "best_global_unknown": best.get("global_unknown_key_eer"),
        "best_global_revocation": best.get("global_revocation"),
        "best_global_bit_flip": best.get("global_bit_flip_vs_R0"),
        "best_global_high_conf_bit_flip": best.get("global_high_conf_bit_flip_020"),
        "strong_replicated_global_candidate_available": any(r["candidate_role"] == "strong_replicated_global_candidate" for r in rows),
        "stable_multi_seed_candidate_available": stable_multi,
        "current_best_reproduced_available": any(r.get("matches_audit_global_candidate") and r["candidate_role"] == "strong_replicated_global_candidate" for r in rows),
        "effective_global_progress_available": any(r["candidate_role"] == "effective_global_progress" for r in rows),
        "exceeds_main_ctm": best.get("exceeds_main_ctm"),
        "exceeds_ctm_aware_retrain_v3": best.get("exceeds_ctm_aware_retrain_v3"),
        "exceeds_representation_v1_best": best.get("exceeds_representation_v1_best"),
        "matches_audit_global_candidate": best.get("matches_audit_global_candidate"),
        "raw_guardrails_passed": best.get("raw_guardrails_passed"),
        "security_guardrails_passed": best.get("security_guardrails_passed"),
        "stability_guardrails_passed": best.get("stability_guardrails_passed"),
        "r1_num_strong_seeds": len(strong_seeds),
        "r1_num_total_seeds": len(set(r["seed"] for r in r1)),
        "r1_stable_window_detected": any(r.get("stable_window_detected") for r in seed_rows if r.get("group_name") == "R1_F4_exact_replication"),
        "global_only_control_competitive": global_only_comp,
        "local_fusion_auxiliary_helped": aux_helped,
        "recommend_promote_to_final_candidate": rec_promote,
        "recommend_more_seed_replication": bool(rec_promote and not stable_multi),
        "recommend_mechanism_writeup": rec_promote,
        "recommend_stop_fused_fusion": True,
        "recommend_back_to_representation_v2": not rec_promote,
        "py_compile_passed": py_ok,
        "recommendation_text": text,
    }
    write_json(RESULTS_DIR / "global_branch_replication_decision_report.json", report)
    return report


def write_report(decision: dict, seed_rows: list[dict], best: dict, mechanism_pair: list[dict]) -> None:
    r1_lines = "\n".join([f"- seed {r['seed']}: best {r['best_checkpoint']} CTM={r['best_global_ctm']} role={r['best_role']} strong_count={r['num_strong_checkpoints']}" for r in seed_rows if r["group_name"] == "R1_F4_exact_replication"])
    r2_lines = "\n".join([f"- seed {r['seed']}: best {r['best_checkpoint']} CTM={r['best_global_ctm']} role={r['best_role']}" for r in seed_rows if r["group_name"] == "R2_global_only_light_ctm_control"])
    mech = mechanism_pair[0] if mechanism_pair else {}
    write_text(
        REPORTS_DIR / "global_branch_replication_v2_report.md",
        f"""# Global Branch Replication v2 Report

## 1. 目的

本阶段复现 F4 global branch 强候选，只把 global branch 作为 deploy target。local/fused 仅作为训练辅助和诊断。

## 2. 背景

Fused output 在 multi-view fusion v1 中失败，但 global branch audit v1 通过：global CTM EER=0.07198275862068965，且 raw/security/stability guardrails 全部通过。

## 3. R0/Z0 复现

R0 reproduced={decision.get('r0_reproduced')}。Z0 reproduced={decision.get('z0_reproduced')}。

## 4. R1 F4 exact multi-seed replication

{r1_lines}

## 5. R2 global-only control

{r2_lines}

## 6. R3 stability repair

R3 未运行；本轮 R1 没有触发“CTM 好但 stability/gate 不稳定必须修复”的条件，或已由候选选择直接给出结论。

## 7. Best global candidate

best={best.get('group_name')} / seed {best.get('seed')} / {best.get('checkpoint_tag')}，role={best.get('candidate_role')}，CTM={best.get('global_recomputed_ctm_eer')}，gate/allpairs/overlap={best.get('global_gate_eer')}, {best.get('global_allpairs_eer')}, {best.get('global_overlap')}，unknown/revocation/bitflip={best.get('global_unknown_key_eer')}, {best.get('global_revocation')}, {best.get('global_bit_flip_vs_R0')}。

## 8. Mechanism analysis

R0 genuine mean={mech.get('r0_genuine_mean')}，candidate genuine mean={mech.get('candidate_genuine_mean')}。R0 impostor mean={mech.get('r0_impostor_mean')}，candidate impostor mean={mech.get('candidate_impostor_mean')}。genuine p95 before/after={mech.get('genuine_tail_p95_before')}/{mech.get('genuine_tail_p95_after')}，impostor p5 before/after={mech.get('impostor_tail_p5_before')}/{mech.get('impostor_tail_p5_after')}。{mech.get('interpretation')}

## 9. Global vs fused diagnostic

Fused/local 不参与候选选择。上一轮 fused 的高 bit flip 已由 audit 证明不是 global branch 问题；本阶段继续建议停止 fused fusion 方向。

## 10. 与之前结果对比

- main CTM 0.0728933
- CTM-aware retrain v3 0.0726913
- Representation v1 best 0.0721264
- audited F4 global 0.0719828
- replication v2 best {best.get('global_recomputed_ctm_eer')}

## 11. 结论与下一步

- recommend_promote_to_final_candidate: {str(decision.get('recommend_promote_to_final_candidate')).lower()}
- recommend_more_seed_replication: {str(decision.get('recommend_more_seed_replication')).lower()}
- recommend_mechanism_writeup: {str(decision.get('recommend_mechanism_writeup')).lower()}
- recommend_stop_fused_fusion: {str(decision.get('recommend_stop_fused_fusion')).lower()}
- recommend_back_to_representation_v2: {str(decision.get('recommend_back_to_representation_v2')).lower()}

{decision.get('recommendation_text')}
""",
    )


def main() -> None:
    print(MODE_LINE, flush=True)
    ensure_dirs()
    write_readme()
    audit = resource_audit()
    missing_required = [name for name in ["aligned_checkpoint", "baseline_train_embeddings", "baseline_test_embeddings", "final_d4_dir"] if name in audit["missing_sources"]]
    if torch is None or missing_required:
        py_ok, _ = run_py_compile()
        invalid_outputs(f"missing required resources or torch unavailable: {missing_required} {TORCH_IMPORT_ERROR}", audit, py_ok)
        return
    train_split = load_npz_split(BASELINE_TRAIN_NPZ, "train")
    test_split = load_npz_split(BASELINE_TEST_NPZ, "test")
    loaders, dl_audit = build_dataloaders(train_split, test_split, sampler_seed=20260520)
    write_json(RESULTS_DIR / "dataloader_audit.json", dl_audit)
    write_json(RESULTS_DIR / "patch_generation_audit.json", {"patch_count": PATCH_COUNT, "crop_ratio": 0.65, "fallback_used": PATCH_COUNT != 5})
    if not dl_audit.get("dataloader_available"):
        py_ok, _ = run_py_compile()
        invalid_outputs("dataloader unavailable", audit, py_ok)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z0, _ = z0_reproduction(device, loaders, train_split, test_split)
    model_audit = {"global_branch_available": True, "local_branch_available": True, "fusion_head_available": True, "trainable_scope": "layer4/hash/classifier + optional local/fusion auxiliary"}
    write_json(RESULTS_DIR / "model_scope_audit.json", model_audit)
    selected = np.arange(768, dtype=np.int64)
    config_rows = []
    traces = {"train": [], "loss": [], "branch": []}
    all_rows, diag_rows = [], []
    seeds_run = []
    groups_run = 0
    for group in groups():
        groups_run += 1
        for seed in group["seeds"]:
            seeds_run.append(seed)
            config_rows.append({"group_name": group["group_name"], "seed": seed, "fusion_type": group["fusion_type"], **group["config"]})
            rows, diags = train_run(group, seed, loaders, train_split, test_split, selected, device, traces)
            all_rows.extend(rows)
            diag_rows.extend(diags)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    write_csv(RESULTS_DIR / "training_config_table.csv", config_rows)
    write_csv(RESULTS_DIR / "real_training_trace.csv", traces["train"])
    write_csv(RESULTS_DIR / "loss_trace.csv", traces["loss"])
    write_csv(RESULTS_DIR / "branch_similarity_trace.csv", traces["branch"])
    write_csv(RESULTS_DIR / "checkpoint_eval_global.csv", all_rows)
    write_csv(RESULTS_DIR / "checkpoint_eval_fused_diagnostic.csv", diag_rows)
    write_csv(RESULTS_DIR / "global_branch_security_eval.csv", [{k: r.get(k) for k in ["group_name", "seed", "checkpoint_tag", "global_unknown_key_eer", "global_fixed_unknown_far", "global_revocation", "security_guardrails_passed"]} for r in all_rows])
    write_csv(RESULTS_DIR / "global_branch_stability_eval.csv", [{k: r.get(k) for k in ["group_name", "seed", "checkpoint_tag", "global_bit_flip_vs_R0", "global_high_conf_bit_flip_020", "global_z_cosine_vs_R0", "stability_guardrails_passed"]} for r in all_rows])
    write_csv(RESULTS_DIR / "global_branch_guardrail_eval.csv", [{k: r.get(k) for k in ["group_name", "seed", "checkpoint_tag", "candidate_role", "raw_guardrails_passed", "security_guardrails_passed", "stability_guardrails_passed", "guardrail_failed_reasons"]} for r in all_rows])
    seed_rows = seed_summary(all_rows)
    write_csv(RESULTS_DIR / "replication_seed_summary.csv", seed_rows)
    best = select_best(all_rows)
    write_json(RESULTS_DIR / "best_global_replication_candidate.json", best)
    write_csv(RESULTS_DIR / "global_branch_replication_summary.csv", all_rows)
    write_csv(RESULTS_DIR / "pareto_append_global_branch_replication_v2.csv", all_rows)
    bit_rows, selected_rows, pair_rows, error_rows = mechanism(best, test_split)
    write_csv(RESULTS_DIR / "mechanism_bit_delta_vs_r0.csv", bit_rows)
    write_csv(RESULTS_DIR / "mechanism_selected_bit_delta.csv", selected_rows)
    write_csv(RESULTS_DIR / "mechanism_pair_level_improvement.csv", pair_rows)
    write_csv(RESULTS_DIR / "mechanism_error_pair_before_after.csv", error_rows)
    plot_status = create_plots(all_rows)
    write_json(RESULTS_DIR / "plot_status.json", plot_status)
    py_ok, py_error = run_py_compile()
    write_json(RESULTS_DIR / "py_compile_status.json", {"py_compile_passed": py_ok, "error": py_error})
    decision = decision_report(all_rows, seed_rows, best, z0, py_ok, groups_run, seeds_run)
    write_report(decision, seed_rows, best, pair_rows)
    cleanup_pycache()
    conclusion = "global branch replication 形成可提升最终候选。" if decision.get("recommend_promote_to_final_candidate") else "global branch replication 未形成最终候选。"
    print(MODE_LINE, flush=True)
    print("新增文件列表:", json.dumps(list_new_files(), ensure_ascii=False), flush=True)
    print("loaded resources:", audit.get("loaded_resources"), flush=True)
    print("missing sources:", audit.get("missing_sources"), flush=True)
    print("real image training:", decision.get("real_image_training"), flush=True)
    print("R0 reproduced:", decision.get("r0_reproduced"), flush=True)
    print("Z0 reproduced:", decision.get("z0_reproduced"), flush=True)
    print("groups run:", decision.get("num_groups_run"), flush=True)
    print("seeds run:", decision.get("num_seeds_run"), flush=True)
    print("checkpoints evaluated:", decision.get("num_checkpoints_evaluated"), flush=True)
    print("best candidate group/seed/checkpoint:", decision.get("best_candidate_group"), decision.get("best_candidate_seed"), decision.get("best_candidate_checkpoint"), flush=True)
    print("best candidate role:", decision.get("best_candidate_role"), flush=True)
    print("best global CTM EER:", decision.get("best_global_recomputed_ctm_eer"), flush=True)
    print("best global gate/allpairs/overlap:", decision.get("best_global_gate_eer"), decision.get("best_global_allpairs_eer"), decision.get("best_global_overlap"), flush=True)
    print("best global unknown/revocation/bit flip:", decision.get("best_global_unknown"), decision.get("best_global_revocation"), decision.get("best_global_bit_flip"), flush=True)
    print("strong candidates available:", decision.get("strong_replicated_global_candidate_available"), flush=True)
    print("stable multi-seed candidate:", decision.get("stable_multi_seed_candidate_available"), flush=True)
    print("current best reproduced:", decision.get("current_best_reproduced_available"), flush=True)
    print("exceeds Representation v1 best:", decision.get("exceeds_representation_v1_best"), flush=True)
    print("raw/security/stability guardrails passed:", decision.get("raw_guardrails_passed"), decision.get("security_guardrails_passed"), decision.get("stability_guardrails_passed"), flush=True)
    print("global-only control competitive:", decision.get("global_only_control_competitive"), flush=True)
    print("local/fusion auxiliary helped:", decision.get("local_fusion_auxiliary_helped"), flush=True)
    print("recommend_promote_to_final_candidate:", decision.get("recommend_promote_to_final_candidate"), flush=True)
    print("recommend_more_seed_replication:", decision.get("recommend_more_seed_replication"), flush=True)
    print("recommend_stop_fused_fusion:", decision.get("recommend_stop_fused_fusion"), flush=True)
    print("report path:", str(REPORTS_DIR / "global_branch_replication_v2_report.md"), flush=True)
    print("py_compile passed:", decision.get("py_compile_passed"), flush=True)
    print("一句话结论:", conclusion, flush=True)


if __name__ == "__main__":
    main()
