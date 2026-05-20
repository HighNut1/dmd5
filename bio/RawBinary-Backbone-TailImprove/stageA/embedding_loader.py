from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


EMBEDDING_KEYS = ("embeddings", "embedding", "features", "raw_embeddings", "X")
USER_ID_KEYS = ("user_ids", "user_id", "labels", "label", "y", "ids")
PATH_KEYS = ("paths", "image_paths", "files", "file_paths")
ORDER_KEYS = ("orders", "order", "impression_ids", "impression_id")


@dataclass
class LoadedEmbeddingSplit:
    split: str
    path: str
    exists: bool
    embeddings: np.ndarray | None = None
    user_ids: np.ndarray | None = None
    paths: np.ndarray | None = None
    order_ids: np.ndarray | None = None
    npz_keys: list[str] = field(default_factory=list)
    has_paths: bool = False
    has_user_ids: bool = False
    has_order: bool = False
    detected_embedding_key: str | None = None
    detected_user_key: str | None = None
    detected_path_key: str | None = None
    detected_order_key: str | None = None
    warnings: list[str] = field(default_factory=list)
    load_status: str = "missing"
    sha256: str | None = None

    @property
    def num_samples(self) -> int:
        return 0 if self.embeddings is None else int(self.embeddings.shape[0])

    @property
    def embedding_dim(self) -> int:
        return 0 if self.embeddings is None else int(self.embeddings.shape[1])

    @property
    def num_users(self) -> int:
        if self.user_ids is None:
            return 0
        return int(len(set(map(str, np.asarray(self.user_ids).tolist()))))


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _pick_key(data: np.lib.npyio.NpzFile, candidates: tuple[str, ...]) -> str | None:
    for key in candidates:
        if key in data.files:
            return key
    return None


def _normalize_string_array(values: np.ndarray | None) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray([str(item) for item in np.asarray(values).tolist()], dtype=object)


def _normalize_int_array(values: np.ndarray | None) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values)
    out = np.empty(arr.shape[0], dtype=np.int64)
    for idx, item in enumerate(arr.tolist()):
        try:
            out[idx] = int(item)
        except Exception:
            out[idx] = -1
    return out


def _parse_user_id_from_path(path_value: str) -> str | None:
    patterns = [
        r"(?:^|[/_\\-])(user[_-]?\d+)(?:[/_\\.-]|$)",
        r"(?:^|[/_\\-])(u\d+)(?:[/_\\.-]|$)",
        r"(?:^|[/_\\-])([A-Z]?\d{2,4})(?:[/_\\.-]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, path_value, flags=re.IGNORECASE)
        if match:
            return str(match.group(1))
    return None


def _parse_order_from_path(path_value: str) -> int | None:
    patterns = [
        r"impression[_-]?(\d+)",
        r"order[_-]?(\d+)",
        r"(?:^|[/_\\-])\d+_(\d+)(?:[_\\.-]|$)",
        r"(?:^|[/_\\-])(\d+)(?:\.[^.]+)?$",
    ]
    for pattern in patterns:
        match = re.search(pattern, path_value, flags=re.IGNORECASE)
        if match:
            try:
                return int(match.group(1))
            except Exception:
                return None
    return None


def _recover_user_ids_from_paths(paths: np.ndarray) -> np.ndarray | None:
    parsed: list[str] = []
    for path_value in np.asarray(paths).tolist():
        user_id = _parse_user_id_from_path(str(path_value))
        if user_id is None:
            return None
        parsed.append(user_id)
    return np.asarray(parsed, dtype=object)


def _recover_order_ids_from_paths(paths: np.ndarray) -> np.ndarray | None:
    parsed: list[int] = []
    for path_value in np.asarray(paths).tolist():
        order_id = _parse_order_from_path(str(path_value))
        if order_id is None:
            return None
        parsed.append(int(order_id))
    return np.asarray(parsed, dtype=np.int64)


def load_embedding_npz(path: str | Path, split: str) -> LoadedEmbeddingSplit:
    npz_path = Path(path)
    result = LoadedEmbeddingSplit(split=str(split), path=str(npz_path), exists=npz_path.exists())
    if not npz_path.exists():
        result.warnings.append(f"{split} embedding missing: {npz_path}")
        result.load_status = "missing"
        return result

    result.sha256 = sha256_file(npz_path)
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            result.npz_keys = list(data.files)

            embedding_key = _pick_key(data, EMBEDDING_KEYS)
            result.detected_embedding_key = embedding_key
            if embedding_key is None:
                result.warnings.append(f"{split}: no embedding key found")
                result.load_status = "failed"
                return result
            embeddings = np.asarray(data[embedding_key], dtype=np.float32)
            if embeddings.ndim != 2:
                result.warnings.append(f"{split}: embeddings are not 2-D, shape={embeddings.shape}")
                result.load_status = "failed"
                return result
            result.embeddings = embeddings

            user_key = _pick_key(data, USER_ID_KEYS)
            result.detected_user_key = user_key
            if user_key is not None:
                result.user_ids = _normalize_string_array(data[user_key])
                result.has_user_ids = True

            path_key = _pick_key(data, PATH_KEYS)
            result.detected_path_key = path_key
            if path_key is not None:
                result.paths = _normalize_string_array(data[path_key])
                result.has_paths = True

            order_key = _pick_key(data, ORDER_KEYS)
            result.detected_order_key = order_key
            if order_key is not None:
                result.order_ids = _normalize_int_array(data[order_key])
                result.has_order = True
    except Exception as exc:
        result.warnings.append(f"{split}: npz load failed: {exc}")
        result.load_status = "failed"
        return result

    if result.user_ids is None and result.paths is not None:
        recovered_user_ids = _recover_user_ids_from_paths(result.paths)
        if recovered_user_ids is not None:
            result.user_ids = recovered_user_ids
            result.has_user_ids = True
            result.warnings.append(f"{split}: user_ids recovered from path")
        else:
            result.warnings.append(f"{split}: user_ids missing and path recovery failed")

    if result.order_ids is None and result.paths is not None:
        recovered_order_ids = _recover_order_ids_from_paths(result.paths)
        if recovered_order_ids is not None:
            result.order_ids = recovered_order_ids
            result.has_order = True
            result.warnings.append(f"{split}: order_ids recovered from path")
        else:
            result.warnings.append(f"{split}: order_ids missing and path recovery failed")

    if result.paths is None and result.embeddings is not None:
        result.paths = np.asarray(["" for _ in range(result.embeddings.shape[0])], dtype=object)
        result.warnings.append(f"{split}: paths missing, filled with empty strings")

    if result.order_ids is None and result.embeddings is not None:
        result.order_ids = np.arange(result.embeddings.shape[0], dtype=np.int64)
        result.warnings.append(f"{split}: order ids unavailable, fallback to row index")

    if result.user_ids is None:
        result.load_status = "failed"
    else:
        result.load_status = "ok"
    return result


def build_input_resource_audit(train_split: LoadedEmbeddingSplit, test_split: LoadedEmbeddingSplit) -> dict[str, Any]:
    warnings = list(train_split.warnings) + list(test_split.warnings)
    load_status = "ok" if train_split.load_status == "ok" and test_split.load_status == "ok" else "failed"
    stagea_valid = bool(
        load_status == "ok"
        and train_split.embeddings is not None
        and test_split.embeddings is not None
        and train_split.user_ids is not None
        and test_split.user_ids is not None
    )
    return {
        "train_embedding_path": train_split.path,
        "test_embedding_path": test_split.path,
        "npz_keys": {
            "train": train_split.npz_keys,
            "test": test_split.npz_keys,
        },
        "train_num_samples": train_split.num_samples,
        "test_num_samples": test_split.num_samples,
        "train_num_users": train_split.num_users,
        "test_num_users": test_split.num_users,
        "embedding_dim": train_split.embedding_dim or test_split.embedding_dim,
        "has_paths": {"train": train_split.has_paths, "test": test_split.has_paths},
        "has_user_ids": {"train": train_split.has_user_ids, "test": test_split.has_user_ids},
        "has_order": {"train": train_split.has_order, "test": test_split.has_order},
        "detected_keys": {
            "train": {
                "embedding": train_split.detected_embedding_key,
                "user": train_split.detected_user_key,
                "path": train_split.detected_path_key,
                "order": train_split.detected_order_key,
            },
            "test": {
                "embedding": test_split.detected_embedding_key,
                "user": test_split.detected_user_key,
                "path": test_split.detected_path_key,
                "order": test_split.detected_order_key,
            },
        },
        "sha256": {
            "train": train_split.sha256,
            "test": test_split.sha256,
        },
        "load_status": load_status,
        "stageA_valid": stagea_valid,
        "warnings": warnings,
    }
