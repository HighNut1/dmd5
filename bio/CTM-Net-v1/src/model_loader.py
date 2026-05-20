"""Read-only model definition and checkpoint discovery for CTM-Net-v1.

This module intentionally does not import torch or instantiate models in
Phase 1. It only locates source files and checkpoint artifacts.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
import hashlib
import importlib.util
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


CHECKPOINT_RE = re.compile(r"((?:/root/|bio/)[^\"'\s,;:]+?\.p(?:th|t))")
ADDITIONAL_SOURCE_LIMIT = 12


def resolve_path(value: Any, project_root: Path) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == project_root.name:
        return project_root.parent / path
    return project_root / path


def expand_scan_paths(patterns: Iterable[str], project_root: Path) -> List[Path]:
    paths: List[Path] = []
    seen = set()
    for pattern in patterns:
        raw = str(pattern)
        matches = glob.glob(raw)
        if not matches:
            maybe = resolve_path(raw, project_root)
            if maybe is not None:
                matches = glob.glob(str(maybe))
        for match in matches:
            path = Path(match).resolve()
            if path.exists() and path not in seen:
                paths.append(path)
                seen.add(path)
    return paths


def safe_stat(path: Path) -> Dict[str, Any]:
    try:
        stat = path.stat()
    except OSError as exc:
        return {"exists": path.exists(), "stat_error": str(exc)}
    return {
        "exists": True,
        "size_bytes": stat.st_size,
        "mtime": stat.st_mtime,
    }


def _is_text_candidate(path: Path) -> bool:
    return path.suffix.lower() in {".py", ".json", ".txt", ".md", ".csv"}


def _read_small_text(path: Path, max_bytes: int = 5_000_000) -> str:
    try:
        if path.stat().st_size > max_bytes:
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def discover_model_definitions(
    project_root: Path,
    scan_paths: Iterable[Path],
    keywords: Iterable[str],
) -> List[Dict[str, Any]]:
    """Find Python files that appear to define the hash backbone."""

    lowered_keywords = [kw.lower() for kw in keywords]
    candidates: List[Dict[str, Any]] = []
    seen = set()
    for root in scan_paths:
        if root.is_file():
            files = [root]
        else:
            files = root.rglob("*.py")
        for path in files:
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            text = _read_small_text(path)
            if not text:
                continue
            hits = [kw for kw in lowered_keywords if kw in text.lower() or kw in path.name.lower()]
            if not hits:
                continue
            candidates.append(
                {
                    "source": str(path),
                    "path": str(path),
                    "relative_path": _safe_relative(path, project_root),
                    "matched_keywords": sorted(set(hits)),
                    "stat": safe_stat(path),
                }
            )
    candidates.sort(key=lambda row: (0 if "fingerprinthashnet" in row["matched_keywords"] else 1, row["path"]))
    return candidates


def _safe_relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _collect_json_checkpoint_fields(obj: Any, project_root: Path) -> List[Tuple[str, Path]]:
    found: List[Tuple[str, Path]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and (value.endswith(".pth") or value.endswith(".pt")):
                resolved = resolve_path(value, project_root)
                if resolved is not None:
                    found.append((str(key), resolved))
            else:
                found.extend(_collect_json_checkpoint_fields(value, project_root))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_json_checkpoint_fields(item, project_root))
    return found


def _add_checkpoint(
    candidates: Dict[str, Dict[str, Any]],
    path: Path,
    source: str,
    priority: int,
    role: str,
) -> None:
    resolved = path.resolve()
    key = str(resolved)
    row = candidates.get(key)
    stat = safe_stat(resolved) if resolved.exists() else {"exists": False}
    if row is None or priority < row["priority"]:
        candidates[key] = {
            "source": source,
            "path": key,
            "role": role,
            "priority": priority,
            "stat": stat,
        }
    else:
        additional = row.setdefault("additional_sources", [])
        if len(additional) < ADDITIONAL_SOURCE_LIMIT:
            additional.append(source)
        else:
            row["additional_sources_omitted"] = row.get("additional_sources_omitted", 0) + 1


def discover_checkpoint_resources(
    config: Dict[str, Any],
    scan_paths: Iterable[Path],
    fallback_log: List[str],
) -> Dict[str, Any]:
    """Locate likely raw hash checkpoints without loading them."""

    project_root = Path(config["project_root"]).resolve()
    model_cfg = config.get("model", {})
    final_d4_cfg = config.get("final_d4", {})
    candidates: Dict[str, Dict[str, Any]] = {}

    embedding_meta = resolve_path(final_d4_cfg.get("embedding_meta_json"), project_root)
    if embedding_meta and embedding_meta.exists():
        try:
            data = json.loads(embedding_meta.read_text(encoding="utf-8"))
            for key, path in _collect_json_checkpoint_fields(data, project_root):
                role = "final_d4_embedding_meta_checkpoint" if key == "model_weights" else "referenced_checkpoint"
                priority = 0 if key == "model_weights" else 3
                _add_checkpoint(candidates, path, f"{embedding_meta}:{key}", priority, role)
        except (OSError, json.JSONDecodeError) as exc:
            fallback_log.append(f"Could not parse embedding meta for checkpoint discovery: {embedding_meta} ({exc})")
    else:
        fallback_log.append(f"Final-D4 embedding meta missing for checkpoint discovery: {embedding_meta}")

    fallback_checkpoint = resolve_path(model_cfg.get("fallback_checkpoint"), project_root)
    if fallback_checkpoint is not None:
        _add_checkpoint(
            candidates,
            fallback_checkpoint,
            "configured fallback_checkpoint",
            10,
            "fallback_hashing_checkpoint",
        )

    preferred_hint = str(final_d4_cfg.get("preferred_checkpoint_hint", ""))
    for root in scan_paths:
        try:
            files = [root] if root.is_file() else list(root.rglob("*"))
        except OSError:
            continue
        for path in files:
            if path.suffix.lower() not in {".pth", ".pt"}:
                continue
            role = "filesystem_checkpoint"
            priority = 20
            if preferred_hint and path.name == preferred_hint:
                role = "final_d4_preferred_hint_match"
                priority = 1
            elif "best_hashing_model" in path.name:
                role = "best_hashing_model"
                priority = 11
            elif "best" in path.name.lower():
                role = "best_checkpoint"
                priority = 15
            _add_checkpoint(candidates, path, "readonly filesystem scan", priority, role)

    for root in scan_paths:
        try:
            files = [root] if root.is_file() else root.rglob("*")
            for path in files:
                if not _is_text_candidate(path):
                    continue
                if "__pycache__" in path.parts:
                    continue
                text = _read_small_text(path)
                if not text:
                    continue
                for match in CHECKPOINT_RE.findall(text):
                    resolved = resolve_path(match, project_root)
                    if resolved is not None:
                        priority = 5
                        role = "text_referenced_checkpoint"
                        if preferred_hint and resolved.name == preferred_hint:
                            priority = 1
                            role = "final_d4_preferred_text_reference"
                        _add_checkpoint(candidates, resolved, f"text reference in {path}", priority, role)
        except OSError:
            continue

    rows = list(candidates.values())
    rows.sort(key=lambda row: (row["priority"], not row["stat"].get("exists", False), row["path"]))
    checkpoint_used = next((row["path"] for row in rows if row["stat"].get("exists")), None)
    if checkpoint_used is None:
        fallback_log.append("No existing checkpoint candidate found.")
    elif rows and rows[0]["path"] != checkpoint_used:
        fallback_log.append(f"Highest-priority checkpoint was unavailable; using {checkpoint_used}")

    max_checkpoint_candidates = int(config.get("audit", {}).get("max_checkpoint_candidates", 80))
    return {
        "checkpoint_used": checkpoint_used,
        "checkpoint_candidates": rows[:max_checkpoint_candidates],
        "num_checkpoint_candidates": len(rows),
    }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def load_phase1_audit(write_root: Path, fallback_log: List[str]) -> Dict[str, Any]:
    audit_path = write_root / "results" / "input_resource_audit.json"
    if not audit_path.exists():
        fallback_log.append(f"Phase 1 audit missing: {audit_path}")
        return {}
    try:
        return json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fallback_log.append(f"Could not read Phase 1 audit: {audit_path} ({exc})")
        return {}


def checkpoint_from_audit_or_config(config: Dict[str, Any], fallback_log: List[str]) -> Optional[Path]:
    project_root = Path(config["project_root"]).resolve()
    write_root = Path(config["write_root"]).resolve()
    audit = load_phase1_audit(write_root, fallback_log)
    checkpoint = audit.get("checkpoint_used") or audit.get("checkpoint")
    if checkpoint:
        path = resolve_path(checkpoint, project_root)
        if path and path.exists():
            return path
        fallback_log.append(f"Audit checkpoint missing on disk: {checkpoint}")
    fallback = resolve_path(config.get("model", {}).get("fallback_checkpoint"), project_root)
    if fallback and fallback.exists():
        fallback_log.append(f"Falling back to configured checkpoint: {fallback}")
        return fallback
    fallback_log.append("No usable checkpoint found in audit or config.")
    return None


def _load_old_resnet34_module(project_root: Path):
    model_path = project_root / "models" / "backbone" / "resnet34" / "model.py"
    if not model_path.exists():
        raise FileNotFoundError(f"Old FingerprintHashNet definition missing: {model_path}")
    spec = importlib.util.spec_from_file_location("ctm_net_v1_old_resnet34_model", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def infer_hash_bit(checkpoint: Dict[str, Any], fallback: int = 1024) -> int:
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    weight = state_dict.get("hash_layer.fc.weight")
    if weight is not None:
        return int(weight.shape[0])
    cfg = checkpoint.get("config", {})
    return int(cfg.get("hash_bit", fallback))


def infer_num_classes(checkpoint: Dict[str, Any], fallback: int = 100) -> int:
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    weight = state_dict.get("classifier.weight")
    if weight is not None:
        return int(weight.shape[0])
    cfg = checkpoint.get("config", {})
    return int(cfg.get("num_classes", fallback))


def load_old_fingerprint_hash_model(
    checkpoint_path: Path,
    project_root: Path,
    device: torch.device,
    fallback_log: List[str],
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load the original FingerprintHashNet and checkpoint for R0 replay."""

    module = _load_old_resnet34_module(project_root)
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(checkpoint)}")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    hash_bit = infer_hash_bit(checkpoint, fallback=1024)
    num_classes = infer_num_classes(checkpoint, fallback=100)
    model = module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        fallback_log.append(f"Checkpoint loaded with missing keys: {missing}")
    if unexpected:
        fallback_log.append(f"Checkpoint loaded with unexpected keys: {unexpected}")
    model.to(device)
    model.eval()
    return model, {
        "source": str(checkpoint_path),
        "checkpoint": str(checkpoint_path),
        "hash_bit": int(hash_bit),
        "num_classes": int(num_classes),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "sha256": sha256_file(checkpoint_path),
    }


def build_eval_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def parse_impression_and_variant(path: str) -> Tuple[int, str]:
    stem = Path(path).stem
    parts = stem.split("_")
    impression = 0
    if len(parts) > 1:
        digits = "".join(ch for ch in parts[1] if ch.isdigit())
        impression = int(digits) if digits else 0
    variant = "_".join(parts[2:]) if len(parts) > 2 else ""
    return impression, variant


class R0FingerprintDataset(Dataset):
    def __init__(self, image_dir: Path, id_to_label: Dict[str, int]) -> None:
        self.image_dir = Path(image_dir)
        self.id_to_label = dict(id_to_label)
        self.transform = build_eval_transform()
        self.image_paths = sorted(
            [
                path
                for path in self.image_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        image_path = self.image_paths[index]
        user_id = image_path.stem.split("_")[0]
        impression_id, variant = parse_impression_and_variant(str(image_path))
        image = Image.open(image_path).convert("RGB")
        return {
            "image": self.transform(image),
            "label": int(self.id_to_label[user_id]),
            "user_id": str(user_id),
            "impression_id": int(impression_id),
            "variant": str(variant),
            "image_path": str(image_path),
        }


def build_r0_datasets(config: Dict[str, Any], fallback_log: List[str]) -> Tuple[R0FingerprintDataset, R0FingerprintDataset]:
    project_root = Path(config["project_root"]).resolve()
    dataset_cfg = config.get("dataset", {})
    train_dir = resolve_path(dataset_cfg.get("current_train_dir"), project_root)
    test_dir = resolve_path(dataset_cfg.get("current_test_dir"), project_root)
    if train_dir is None or not train_dir.exists():
        raise FileNotFoundError(f"R0 train directory missing: {train_dir}")
    if test_dir is None or not test_dir.exists():
        raise FileNotFoundError(f"R0 test directory missing: {test_dir}")
    train_ids = {path.stem.split("_")[0] for path in train_dir.iterdir() if path.is_file()}
    test_ids = {path.stem.split("_")[0] for path in test_dir.iterdir() if path.is_file()}
    id_to_label = {finger_id: idx for idx, finger_id in enumerate(sorted(train_ids | test_ids))}
    if not id_to_label:
        raise ValueError("No finger IDs found for R0 datasets.")
    overlap = sorted(train_ids & test_ids)
    if overlap:
        fallback_log.append(f"R0 dataset train/test finger overlap detected: {overlap[:20]}")
    return R0FingerprintDataset(train_dir, id_to_label), R0FingerprintDataset(test_dir, id_to_label)


def _forward_prebinary(model: torch.nn.Module, images: torch.Tensor, beta: float) -> torch.Tensor:
    del beta
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    return model.hash_layer.fc(features)


def _records_to_npz(records: List[Dict[str, Any]], save_path: Path) -> Dict[str, Any]:
    if not records:
        raise ValueError(f"No records to save: {save_path}")
    embeddings = np.stack([record["embedding"] for record in records]).astype(np.float32, copy=False)
    denom = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    norm_embeddings = (embeddings / denom).astype(np.float32, copy=False)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        save_path,
        embeddings=embeddings,
        norm_embeddings=norm_embeddings,
        labels=np.asarray([record["label"] for record in records], dtype=np.int64),
        user_ids=np.asarray([record["user_id"] for record in records], dtype=np.str_),
        impression_ids=np.asarray([record["impression_id"] for record in records], dtype=np.int32),
        variants=np.asarray([record["variant"] for record in records], dtype=np.str_),
        image_paths=np.asarray([record["image_path"] for record in records], dtype=np.str_),
    )
    return {
        "source": str(save_path),
        "path": str(save_path),
        "num_records": int(len(records)),
        "embedding_shape": [int(x) for x in embeddings.shape],
        "sha256": sha256_file(save_path),
    }


def export_r0_replay_embeddings(config: Dict[str, Any], fallback_log: List[str]) -> Dict[str, Any]:
    """Load R0 checkpoint and export train/test prebinary embeddings into CTM-Net-v1 cache."""

    project_root = Path(config["project_root"]).resolve()
    write_root = Path(config["write_root"]).resolve()
    r0_cfg = config.get("r0_replay", {})
    cache_dir = write_root / "cache" / "r0_replay"
    train_npz = cache_dir / "train_embeddings.npz"
    test_npz = cache_dir / "test_embeddings.npz"
    meta_path = cache_dir / "meta.json"
    checkpoint_path = checkpoint_from_audit_or_config(config, fallback_log)
    if checkpoint_path is None:
        raise FileNotFoundError("No checkpoint available for R0 replay.")
    checkpoint_sha = sha256_file(checkpoint_path)

    if bool(r0_cfg.get("use_embedding_cache", True)) and meta_path.exists() and train_npz.exists() and test_npz.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached.get("checkpoint_used") == str(checkpoint_path) and cached.get("checkpoint_sha256") == checkpoint_sha:
                cached["cache_reused"] = True
                return cached
        except (OSError, json.JSONDecodeError) as exc:
            fallback_log.append(f"Could not read R0 cache meta; rebuilding: {meta_path} ({exc})")

    device = torch.device(r0_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, model_info = load_old_fingerprint_hash_model(checkpoint_path, project_root, device, fallback_log)
    train_dataset, test_dataset = build_r0_datasets(config, fallback_log)
    batch_size = int(r0_cfg.get("batch_size", 64))
    num_workers = int(r0_cfg.get("num_workers", 0))
    beta = float(r0_cfg.get("eval_beta", 31.0))

    def extract(dataset: Dataset, split: str) -> List[Dict[str, Any]]:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        records: List[Dict[str, Any]] = []
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device, non_blocking=True)
                vectors = _forward_prebinary(model, images, beta=beta)
                vectors_np = vectors.detach().cpu().numpy().astype(np.float32, copy=False)
                for idx in range(vectors_np.shape[0]):
                    records.append(
                        {
                            "split": split,
                            "label": int(batch["label"][idx]),
                            "user_id": str(batch["user_id"][idx]),
                            "impression_id": int(batch["impression_id"][idx]),
                            "variant": str(batch["variant"][idx]),
                            "image_path": str(batch["image_path"][idx]),
                            "embedding": vectors_np[idx],
                        }
                    )
        return records

    train_summary = _records_to_npz(extract(train_dataset, "train"), train_npz)
    test_summary = _records_to_npz(extract(test_dataset, "test"), test_npz)
    meta = {
        "source": "CTM-Net-v1 model_loader.export_r0_replay_embeddings",
        "mode": "r0_checkpoint_replay_export",
        "cache_reused": False,
        "checkpoint_used": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "model_info": model_info,
        "embedding_source": "prebinary",
        "eval_beta": beta,
        "device": str(device),
        "train_export": train_summary,
        "test_export": test_summary,
        "dataset_source": {
            "train_dir": str(resolve_path(config.get("dataset", {}).get("current_train_dir"), project_root)),
            "test_dir": str(resolve_path(config.get("dataset", {}).get("current_test_dir"), project_root)),
        },
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta
