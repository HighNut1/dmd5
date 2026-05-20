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
    "CTM-AWARE-BINARY-HEAD-V3 MODE: moderate-free feature-level binary head; enlarge residual/tau/hash-head "
    "freedom under security and stability guardrails; no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = STAGE_ROOT / "configs" / "ctm_aware_binary_head_v3_config.json"
CACHE_DIR = STAGE_ROOT / "cache"
CHECKPOINTS_DIR = STAGE_ROOT / "checkpoints"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
RESULTS_DIR = STAGE_ROOT / "results"
PLOTS_DIR = STAGE_ROOT / "plots"
REPORTS_DIR = STAGE_ROOT / "reports"
MODELS_DIR = STAGE_ROOT / "models"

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

R0_TARGETS = {
    "full1024_gate_eer": 0.07816091954022988,
    "allpairs_eer": 0.0927801724137931,
    "overlap_proxy": 0.056689453124999956,
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "unknown_key_eer": 0.0,
    "revocation": 0.4090270671248436,
    "selected_bit_quality_gap": 0.43661274332468797,
    "weighted_hamming_gap": 0.28913826828261524,
}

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


def resolve_device(config: dict[str, Any]) -> torch.device:
    requested = str(config.get("runtime", {}).get("device", "cuda_if_available"))
    if requested == "cuda_if_available":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside CTM-Aware-Binary-Head/v3: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_stage_dirs() -> None:
    for path in (CACHE_DIR, CHECKPOINTS_DIR, EMBEDDINGS_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, MODELS_DIR, STAGE_ROOT / "configs"):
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


def safe_corr(left: Any, right: Any) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 2:
        return math.nan
    x = x[mask]
    y = y[mask]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def minmax_normalize(values: Any, fallback: float = 0.5) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=float(fallback), posinf=float(fallback), neginf=float(fallback))
    lo = float(np.min(arr)) if arr.size else 0.0
    hi = float(np.max(arr)) if arr.size else 0.0
    if hi - lo <= 1e-12:
        return np.full(arr.shape, float(fallback), dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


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
    set_no_bytecode()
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
        _METRIC_MODULE = _load_module("binary_head_stageb_metric_utils", STAGEB_METRIC_UTILS_FILE)
        sys.modules["metric_utils"] = _METRIC_MODULE
    return _METRIC_MODULE


def get_d4_adapter():
    global _D4_MODULE
    if _D4_MODULE is None:
        sys.modules["metric_utils"] = get_metric_utils()
        with prepend_sys_path(STAGEB_METRIC_UTILS_FILE.parent):
            _D4_MODULE = _load_module("binary_head_stageb_d4_adapter", STAGEB_D4_ADAPTER_FILE)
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


def load_original_model_module():
    return _load_module("binary_head_original_resnet34_hash_model", MODEL_FILE)


def load_aligned_base_model(checkpoint_path: str | Path, *, device: torch.device) -> tuple[nn.Module, Any, int]:
    resolved = Path(checkpoint_path).resolve()
    if resolved != REQUIRED_ALIGNED_CHECKPOINT:
        raise RuntimeError(f"only the required aligned checkpoint may initialize Binary Head v3: {resolved}")
    aligned_payload = read_json(BEST_ALIGNED_JSON) if BEST_ALIGNED_JSON.exists() else {}
    decision = read_json(LOADER_ALIGN_DECISION_JSON) if LOADER_ALIGN_DECISION_JSON.exists() else {}
    loader_name = str(aligned_payload.get("best_loader_name", "kc_nct_improve_loader"))
    module = _load_module("binary_head_loader_align_variants", LOADER_ALIGN_MODEL_LOADER_FILE)
    loader_map = {
        "stageB_current_loader": module.load_stageb_current_loader,
        "raw_backbone_loader": module.load_raw_backbone_loader,
        "kc_nct_improve_loader": module.load_kc_nct_improve_loader,
        "state_dict_key_adaptive_loader": module.load_state_dict_key_adaptive_loader,
    }
    if loader_name not in loader_map:
        raise RuntimeError(f"unsupported aligned loader: {loader_name}")
    artifact = loader_map[loader_name](resolved, device)
    if artifact.model is None or str(artifact.load_status) not in {"ok", "ok_partial"}:
        raise RuntimeError(f"aligned checkpoint load failed via {loader_name}: {artifact.notes}")
    model_module = load_original_model_module()
    criterion = model_module.HashLoss(alpha_2=0.01, alpha_3=0.01)
    info = {
        "loader_name": loader_name,
        "checkpoint_path": str(resolved),
        "model_class": str(artifact.model_class),
        "num_classes": int(artifact.num_classes or 0),
        "output_dim": int(artifact.output_dim or 0),
        "load_status": str(artifact.load_status),
        "missing_keys": list(artifact.missing_keys_sample),
        "unexpected_keys": list(artifact.unexpected_keys_sample),
        "best_aligned_candidate": aligned_payload,
        "loader_align_decision": decision,
    }
    _LAST_LOAD_INFO.clear()
    _LAST_LOAD_INFO.update(info)
    return artifact.model.to(device), criterion, int(artifact.num_classes or 0)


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


def build_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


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
            order_ids = list(range(len(paths)))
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
        return tensor, int(self.labels[index]), str(self.user_ids[index]), str(path), int(self.order_ids[index]), str(self.variants[index])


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


def build_sequential_loader(dataset: Dataset, *, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), drop_last=False, pin_memory=torch.cuda.is_available())


def load_baseline_split(split: str):
    metric_utils = get_metric_utils()
    return metric_utils.load_embedding_npz(BASELINE_TRAIN_NPZ if split == "train" else BASELINE_TEST_NPZ, split)


def _feature_cache_path(split: str) -> Path:
    return CACHE_DIR / f"aligned_backbone_features_{split}.npz"


def _baseline_prebinary_payload(split_name: str, *, checkpoint_sha256: str, head_input_source: str) -> dict[str, np.ndarray]:
    npz_path = BASELINE_TRAIN_NPZ if split_name == "train" else BASELINE_TEST_NPZ
    with np.load(npz_path, allow_pickle=False) as data:
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        payload = {
            "features": embeddings.copy(),
            "z_ref": embeddings.copy(),
            "labels": np.asarray(data["labels"], dtype=np.int64),
            "user_ids": np.asarray(data["user_ids"]).astype(str),
            "image_paths": np.asarray(data["image_paths"]).astype(str),
            "impression_ids": np.asarray(data["impression_ids"], dtype=np.int64),
            "variants": np.asarray(data["variants"]).astype(str) if "variants" in data.files else np.asarray(["" for _ in range(embeddings.shape[0])]),
            "checkpoint_sha256": np.asarray(str(checkpoint_sha256)),
            "head_input_source": np.asarray(str(head_input_source)),
        }
    return payload


def extract_or_load_feature_cache(
    base_model: nn.Module,
    *,
    checkpoint_sha256: str,
    checkpoint_num_classes: int,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    ensure_dir(CACHE_DIR)
    head_input_source = str(config.get("model", {}).get("head_input_source", "backbone_feature"))
    if head_input_source == "baseline_prebinary_passthrough":
        out: dict[str, dict[str, np.ndarray]] = {}
        for split_name in ("train", "test"):
            cache_path = _feature_cache_path(split_name)
            if cache_path.exists():
                try:
                    with np.load(cache_path, allow_pickle=False) as data:
                        source_ok = "head_input_source" in data.files and str(data["head_input_source"].item()) == head_input_source
                        sha_ok = str(data["checkpoint_sha256"].item()) == str(checkpoint_sha256)
                        if source_ok and sha_ok and int(data["features"].shape[1]) == int(config.get("model", {}).get("hash_dim", 1024)):
                            out[split_name] = {key: np.asarray(data[key]) for key in data.files}
                            continue
                except Exception:
                    pass
            payload = _baseline_prebinary_payload(split_name, checkpoint_sha256=checkpoint_sha256, head_input_source=head_input_source)
            np.savez_compressed(cache_path, **payload)
            out[split_name] = payload
        return out

    bundle = build_dataset_bundle(checkpoint_num_classes=checkpoint_num_classes)
    out: dict[str, dict[str, np.ndarray]] = {}
    batch_size = int(config.get("runtime", {}).get("batch_size_export", 128))
    num_workers = int(config.get("runtime", {}).get("num_workers", 0))
    base_model.eval()
    freeze_batchnorm_and_dropout(base_model)
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)

    for split_name, dataset in (("train", bundle.train_dataset), ("test", bundle.test_dataset)):
        cache_path = _feature_cache_path(split_name)
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    source_ok = "head_input_source" not in data.files or str(data["head_input_source"].item()) == head_input_source
                    if source_ok and "z_base_model" in data.files and str(data["checkpoint_sha256"].item()) == str(checkpoint_sha256):
                        out[split_name] = {key: np.asarray(data[key]) for key in data.files}
                        continue
            except Exception:
                pass
        loader = build_sequential_loader(dataset, batch_size=batch_size, num_workers=num_workers)
        features_chunks: list[np.ndarray] = []
        z_chunks: list[np.ndarray] = []
        labels: list[int] = []
        user_ids: list[str] = []
        paths: list[str] = []
        order_ids: list[int] = []
        variants: list[str] = []
        with torch.no_grad():
            for images, batch_labels, batch_users, batch_paths, batch_orders, batch_variants in loader:
                images = images.to(device, non_blocking=True)
                features = base_model.backbone(images)
                features = features.view(features.size(0), -1)
                z_ref = base_model.hash_layer.fc(features)
                features_chunks.append(features.detach().cpu().numpy().astype(np.float32, copy=False))
                z_chunks.append(z_ref.detach().cpu().numpy().astype(np.float32, copy=False))
                labels.extend([int(item) for item in batch_labels.numpy().tolist()])
                user_ids.extend([str(item) for item in batch_users])
                paths.extend([str(item) for item in batch_paths])
                order_ids.extend([int(item) for item in batch_orders.numpy().tolist()])
                variants.extend([str(item) for item in batch_variants])
        baseline_path = BASELINE_TRAIN_NPZ if split_name == "train" else BASELINE_TEST_NPZ
        with np.load(baseline_path, allow_pickle=False) as baseline_data:
            z_anchor = np.asarray(baseline_data["embeddings"], dtype=np.float32)
        z_base_model = np.concatenate(z_chunks, axis=0).astype(np.float32, copy=False)
        payload = {
            "features": np.concatenate(features_chunks, axis=0).astype(np.float32, copy=False),
            "z_ref": z_anchor.astype(np.float32, copy=False),
            "z_base_model": z_base_model,
            "labels": np.asarray(labels, dtype=np.int64),
            "user_ids": np.asarray(user_ids),
            "image_paths": np.asarray(paths),
            "impression_ids": np.asarray(order_ids, dtype=np.int64),
            "variants": np.asarray(variants),
            "checkpoint_sha256": np.asarray(str(checkpoint_sha256)),
            "head_input_source": np.asarray(str(head_input_source)),
        }
        np.savez_compressed(cache_path, **payload)
        out[split_name] = payload
    return out
