from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import shutil
import sys
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms


MODE_LINE = (
    "CTM-AWARE-BINARY-RETRAIN-V3 MODE: guardrail repair for hard-tail CTM-aware binarization; "
    "preserve weighted-gap gain while restoring gate/allpairs/overlap; no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = STAGE_ROOT / "configs" / "ctm_aware_binary_retrain_v3_config.json"
CACHE_DIR = STAGE_ROOT / "cache"
CHECKPOINTS_DIR = STAGE_ROOT / "checkpoints"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
SCORE_RECORDS_DIR = STAGE_ROOT / "score_records"
RESULTS_DIR = STAGE_ROOT / "results"
PLOTS_DIR = STAGE_ROOT / "plots"
REPORTS_DIR = STAGE_ROOT / "reports"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
MODEL_FILE = BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py"
LOADER_ALIGN_MODEL_LOADER_FILE = (
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB_loader_align" / "model_loader_variants.py"
)
BEST_ALIGNED_JSON = (
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB_loader_align" / "results" / "best_aligned_candidate.json"
)
LOADER_ALIGN_DECISION_JSON = (
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB_loader_align" / "results" / "loader_align_decision_report.json"
)
STAGEB_METRIC_UTILS_FILE = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB" / "metric_utils.py"
STAGEB_D4_ADAPTER_FILE = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB" / "d4_eval_adapter.py"

BASELINE_TRAIN_NPZ = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "train_embeddings.npz"
)
BASELINE_TEST_NPZ = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "test_embeddings.npz"
)
REQUIRED_ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
).resolve()

_METRIC_MODULE: Any | None = None
_D4_MODULE: Any | None = None
_LAST_LOAD_INFO: dict[str, Any] = {}
_CANONICAL_CACHE: dict[str, dict[str, Any]] = {}


def set_no_bytecode() -> None:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.dont_write_bytecode = True


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside CTM-Aware-Binary-Retrain/v3: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_stage_dirs() -> None:
    for path in (CACHE_DIR, CHECKPOINTS_DIR, EMBEDDINGS_DIR, SCORE_RECORDS_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, STAGE_ROOT / "configs"):
        ensure_dir(path)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    return value


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(text), encoding="utf-8")


def stringify_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        fvalue = float(value)
        if math.isnan(fvalue) or math.isinf(fvalue):
            return "NaN"
        return repr(fvalue)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    return value


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        ordered: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(str(key))
                    ordered.append(str(key))
        fieldnames = ordered
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: stringify_csv_value(row.get(key)) for key in fieldnames})


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_float(value: Any) -> float:
    if value in (None, "", "NaN", "nan", "N/A", "n/a", "unavailable"):
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except Exception:
        return math.nan


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    return read_json(path)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def list_stage_files() -> list[str]:
    return [str(path.relative_to(STAGE_ROOT)) for path in sorted(STAGE_ROOT.rglob("*")) if path.is_file()]


def remove_local_pycache(root: str | Path = STAGE_ROOT) -> list[str]:
    removed: list[str] = []
    for cache_dir in sorted(Path(root).rglob("__pycache__")):
        assert_inside_stage(cache_dir)
        shutil.rmtree(cache_dir, ignore_errors=True)
        removed.append(str(cache_dir.relative_to(STAGE_ROOT)))
    return removed


def audit_input_resources(config: dict[str, Any]) -> dict[str, Any]:
    resources: list[dict[str, Any]] = []
    loaded: list[str] = []
    missing: list[str] = []
    for resource_id, meta in config.get("inputs", {}).items():
        path = Path(str(meta.get("path", "")))
        exists = path.exists()
        entry = {
            "resource_id": str(resource_id),
            "path": str(path),
            "required": bool(meta.get("required", False)),
            "exists": bool(exists),
            "kind": "dir" if path.is_dir() else "file",
            "status": "loaded" if exists else "missing",
        }
        resources.append(entry)
        if exists:
            loaded.append(str(resource_id))
        else:
            missing.append(str(resource_id))
    return {
        "generated_utc": now_utc_iso(),
        "mode_line": MODE_LINE,
        "stage_root": str(STAGE_ROOT),
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resource_status": resources,
    }


def _load_module(module_name: str, path: str | Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def prepend_sys_path(*items: Path):
    added: list[str] = []
    for item in items:
        text = str(item)
        if text not in sys.path:
            sys.path.insert(0, text)
            added.append(text)
    try:
        yield
    finally:
        for text in added:
            if text in sys.path:
                sys.path.remove(text)


def get_metric_utils():
    global _METRIC_MODULE
    if _METRIC_MODULE is None:
        _METRIC_MODULE = _load_module("bqct_ctm_aware_stageb_metric_utils", STAGEB_METRIC_UTILS_FILE)
        sys.modules["metric_utils"] = _METRIC_MODULE
    return _METRIC_MODULE


def get_d4_adapter():
    global _D4_MODULE
    if _D4_MODULE is None:
        sys.modules["metric_utils"] = get_metric_utils()
        with prepend_sys_path(STAGEB_METRIC_UTILS_FILE.parent):
            _D4_MODULE = _load_module("bqct_ctm_aware_stageb_d4_adapter", STAGEB_D4_ADAPTER_FILE)
    return _D4_MODULE


class HashExportWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, hash_layer: nn.Module, classifier: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.hash_layer = hash_layer
        self.classifier = classifier

    def forward(self, images: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        features = features.view(features.size(0), -1)
        z = self.hash_layer.fc(features)
        soft_b = torch.tanh(float(beta) * z)
        logits = self.classifier(soft_b)
        return {
            "features": features,
            "z": z,
            "prebinary": z,
            "soft_b": soft_b,
            "binary_template": torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z)),
            "logits": logits,
        }


def checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if payload and all(torch.is_tensor(value) for value in payload.values()):
            return payload
    raise ValueError("unsupported checkpoint payload")


def _find_tensor_by_suffix(state_dict: dict[str, Any], suffix: str) -> torch.Tensor | None:
    if suffix in state_dict and torch.is_tensor(state_dict[suffix]):
        return state_dict[suffix]
    for key, value in state_dict.items():
        if str(key).endswith(suffix) and torch.is_tensor(value):
            return value
    return None


def _infer_num_classes(state_dict: dict[str, Any]) -> int:
    weight = _find_tensor_by_suffix(state_dict, "classifier.weight")
    if weight is None:
        raise KeyError("classifier.weight not found")
    return int(weight.shape[0])


def _infer_hash_bit(state_dict: dict[str, Any]) -> int:
    weight = _find_tensor_by_suffix(state_dict, "hash_layer.fc.weight")
    if weight is None:
        raise KeyError("hash_layer.fc.weight not found")
    return int(weight.shape[0])


def load_original_model_module():
    return _load_module("bqct_ctm_aware_original_resnet34_hash_model", MODEL_FILE)


def _wrap_original_model(model: nn.Module) -> HashExportWrapper:
    return HashExportWrapper(model.backbone, model.hash_layer, model.classifier)


def _load_aligned_checkpoint(checkpoint_path: str | Path, device: torch.device) -> tuple[nn.Module, Any, int, dict[str, Any]]:
    aligned_payload = read_json(BEST_ALIGNED_JSON) if BEST_ALIGNED_JSON.exists() else {}
    decision = read_json(LOADER_ALIGN_DECISION_JSON) if LOADER_ALIGN_DECISION_JSON.exists() else {}
    loader_name = str(aligned_payload.get("best_loader_name", "kc_nct_improve_loader"))
    module = _load_module("bqct_ctm_aware_loader_align_variants", LOADER_ALIGN_MODEL_LOADER_FILE)
    loader_map = {
        "stageB_current_loader": module.load_stageb_current_loader,
        "raw_backbone_loader": module.load_raw_backbone_loader,
        "kc_nct_improve_loader": module.load_kc_nct_improve_loader,
        "state_dict_key_adaptive_loader": module.load_state_dict_key_adaptive_loader,
    }
    if loader_name not in loader_map:
        raise RuntimeError(f"unsupported aligned loader: {loader_name}")
    artifact = loader_map[loader_name](checkpoint_path, device)
    if artifact.model is None or str(artifact.load_status) not in {"ok", "ok_partial"}:
        raise RuntimeError(f"aligned checkpoint load failed via {loader_name}: {artifact.notes}")
    model_module = load_original_model_module()
    criterion = model_module.HashLoss(alpha_2=0.01, alpha_3=0.01)
    info = {
        "loader_name": loader_name,
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "model_class": str(artifact.model_class),
        "num_classes": int(artifact.num_classes or 0),
        "output_dim": int(artifact.output_dim or 0),
        "load_status": str(artifact.load_status),
        "missing_keys": list(artifact.missing_keys_sample),
        "unexpected_keys": list(artifact.unexpected_keys_sample),
        "best_aligned_candidate": aligned_payload,
        "loader_align_decision": decision,
    }
    return artifact.model.to(device), criterion, int(artifact.num_classes or 0), info


def _load_local_or_wrapped_checkpoint(checkpoint_path: str | Path, device: torch.device) -> tuple[nn.Module, Any, int, dict[str, Any]]:
    model_module = load_original_model_module()
    payload = torch.load(Path(checkpoint_path), map_location=device)
    state_dict = checkpoint_state_dict(payload)
    num_classes = int(payload.get("checkpoint_num_classes", _infer_num_classes(state_dict))) if isinstance(payload, dict) else _infer_num_classes(state_dict)
    hash_bit = _infer_hash_bit(state_dict)
    with redirect_stdout(io.StringIO()):
        original = model_module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    incompatible = original.load_state_dict(state_dict, strict=False)
    model = _wrap_original_model(original).to(device)
    criterion = model_module.HashLoss(alpha_2=0.01, alpha_3=0.01)
    info = {
        "loader_name": "local_ctm_aware_checkpoint_loader",
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "model_class": type(original).__name__,
        "num_classes": int(num_classes),
        "output_dim": int(hash_bit),
        "load_status": "ok" if not incompatible.missing_keys and not incompatible.unexpected_keys else "ok_partial",
        "missing_keys": [str(item) for item in incompatible.missing_keys[:8]],
        "unexpected_keys": [str(item) for item in incompatible.unexpected_keys[:8]],
    }
    return model, criterion, int(num_classes), info


def load_model_from_checkpoint(checkpoint_path: str | Path, *, device: torch.device) -> tuple[nn.Module, Any, int]:
    resolved = Path(checkpoint_path).resolve()
    if resolved == REQUIRED_ALIGNED_CHECKPOINT:
        model, criterion, num_classes, info = _load_aligned_checkpoint(resolved, device)
    else:
        if STAGE_ROOT.resolve() not in resolved.parents:
            raise RuntimeError(f"only the aligned checkpoint or local ctm_aware checkpoints are allowed: {resolved}")
        model, criterion, num_classes, info = _load_local_or_wrapped_checkpoint(resolved, device)
    _LAST_LOAD_INFO.clear()
    _LAST_LOAD_INFO.update(info)
    return model, criterion, num_classes


def get_last_load_info() -> dict[str, Any]:
    return dict(_LAST_LOAD_INFO)


def freeze_batchnorm_and_dropout(model: nn.Module, *, affine_trainable: bool = False) -> dict[str, Any]:
    bn_count = 0
    dropout_count = 0
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            dropout_count += 1
            module.eval()
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            bn_count += 1
            module.eval()
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = bool(affine_trainable)
    return {
        "bn_module_count": int(bn_count),
        "dropout_module_count": int(dropout_count),
        "bn_affine_trainable": bool(affine_trainable),
    }


def apply_freeze_mode(
    model: nn.Module,
    *,
    freeze_mode: str = "none",
    bn_eval_mode: bool = True,
    bn_affine_trainable: bool = False,
) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad = True
    if str(freeze_mode) == "freeze_backbone_hashonly":
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
    bn_info = {"bn_module_count": 0, "dropout_module_count": 0, "bn_affine_trainable": bool(bn_affine_trainable)}
    if bool(bn_eval_mode):
        bn_info = freeze_batchnorm_and_dropout(model, affine_trainable=bool(bn_affine_trainable))
    total_params = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable_params = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    return {
        "num_total_params": int(total_params),
        "num_trainable_params": int(trainable_params),
        "freeze_mode": str(freeze_mode),
        "bn_eval_mode": bool(bn_eval_mode),
        "freeze_bn": bool(bn_eval_mode),
        **bn_info,
    }


def build_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def parse_user_id(path: str | Path) -> str:
    return Path(path).name.split("_")[0]


def parse_order_id(path: str | Path) -> int:
    parts = Path(path).stem.split("_")
    if len(parts) >= 2:
        digits = "".join(ch for ch in parts[1] if ch.isdigit())
        return int(digits) if digits else 0
    return 0


def parse_variant(path: str | Path) -> str:
    parts = Path(path).stem.split("_")
    return "_".join(parts[2:]) if len(parts) > 2 else ""


def _load_canonical_split(split_name: str) -> dict[str, Any]:
    if split_name in _CANONICAL_CACHE:
        return _CANONICAL_CACHE[split_name]
    npz_path = BASELINE_TRAIN_NPZ if split_name == "train" else BASELINE_TEST_NPZ
    with np.load(npz_path, allow_pickle=False) as data:
        paths = [str(path) for path in np.asarray(data["image_paths"]).tolist()]
        user_ids = [str(item) for item in np.asarray(data["user_ids"]).tolist()]
        labels = [int(item) for item in np.asarray(data["labels"]).tolist()]
        if "impression_ids" in data.files:
            order_ids = [int(item) for item in np.asarray(data["impression_ids"]).tolist()]
        else:
            order_ids = [parse_order_id(path) for path in paths]
        if "variants" in data.files:
            variants = [str(item) for item in np.asarray(data["variants"]).tolist()]
        else:
            variants = [parse_variant(path) for path in paths]
    payload = {
        "paths": paths,
        "user_ids": user_ids,
        "labels": labels,
        "order_ids": order_ids,
        "variants": variants,
    }
    _CANONICAL_CACHE[split_name] = payload
    return payload


class CanonicalFingerprintDataset(Dataset):
    def __init__(self, split: dict[str, Any], transform=None) -> None:
        self.image_paths = [str(path) for path in split["paths"]]
        self.user_ids = [str(item) for item in split["user_ids"]]
        self.labels = [int(item) for item in split["labels"]]
        self.order_ids = [int(item) for item in split["order_ids"]]
        self.variants = [str(item) for item in split["variants"]]
        self.transform = transform or build_transform()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return tensor, int(self.labels[index]), str(self.user_ids[index]), str(path)


@dataclass
class DatasetBundle:
    train_dataset: CanonicalFingerprintDataset
    test_dataset: CanonicalFingerprintDataset
    checkpoint_num_classes: int


def build_dataset_bundle(*, checkpoint_num_classes: int) -> DatasetBundle:
    transform = build_transform()
    train_split = _load_canonical_split("train")
    test_split = _load_canonical_split("test")
    max_label = max(max(train_split["labels"]), max(test_split["labels"]))
    if int(checkpoint_num_classes) <= int(max_label):
        raise ValueError(f"checkpoint classes {checkpoint_num_classes} smaller than max canonical label {max_label}")
    return DatasetBundle(
        train_dataset=CanonicalFingerprintDataset(train_split, transform=transform),
        test_dataset=CanonicalFingerprintDataset(test_split, transform=transform),
        checkpoint_num_classes=int(checkpoint_num_classes),
    )


class IdentityBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        labels: list[int],
        user_ids: list[str],
        *,
        users_per_batch: int,
        samples_per_user: int,
        num_batches: int,
        seed: int,
    ) -> None:
        self.labels = [int(item) for item in labels]
        self.user_ids = [str(item) for item in user_ids]
        self.users_per_batch = int(users_per_batch)
        self.samples_per_user = int(samples_per_user)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.epoch = 0
        grouped: dict[str, list[int]] = {}
        for idx, user_id in enumerate(self.user_ids):
            grouped.setdefault(user_id, []).append(idx)
        self.grouped = {key: value for key, value in sorted(grouped.items()) if value}
        self.users = list(self.grouped.keys())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 10007)
        for _ in range(self.num_batches):
            chosen_users = rng.sample(self.users, k=min(self.users_per_batch, len(self.users)))
            batch: list[int] = []
            for user_id in chosen_users:
                indices = self.grouped[user_id]
                if len(indices) >= self.samples_per_user:
                    batch.extend(rng.sample(indices, k=self.samples_per_user))
                else:
                    batch.extend(rng.choice(indices) for _ in range(self.samples_per_user))
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return int(self.num_batches)


def build_train_loader(dataset: CanonicalFingerprintDataset, group_cfg: dict[str, Any]) -> DataLoader:
    sampler = IdentityBatchSampler(
        dataset.labels,
        dataset.user_ids,
        users_per_batch=int(group_cfg.get("users_per_batch", 4)),
        samples_per_user=int(group_cfg.get("samples_per_user", 4)),
        num_batches=int(group_cfg.get("max_batches", 20)),
        seed=int(group_cfg.get("seed", 20260508)),
    )
    return DataLoader(dataset, batch_sampler=sampler, num_workers=int(group_cfg.get("num_workers", 0)), pin_memory=torch.cuda.is_available())


def build_sequential_loader(dataset: Dataset, *, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), drop_last=False, pin_memory=torch.cuda.is_available())
