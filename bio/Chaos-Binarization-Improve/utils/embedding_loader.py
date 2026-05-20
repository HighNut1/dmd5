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
    loaded_npz_keys: list[str] = field(default_factory=list)
    has_paths: bool = False
    has_user_ids: bool = False
    has_order: bool = False
    detected_embedding_key: str | None = None
    detected_user_key: str | None = None
    detected_path_key: str | None = None
    detected_order_key: str | None = None
    warnings: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    recovered_from_path: list[str] = field(default_factory=list)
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
        return int(len(set(map(str, self.user_ids.tolist()))))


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
    for name in candidates:
        if name in data.files:
            return name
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
    for path_value in paths.tolist():
        user_id = _parse_user_id_from_path(str(path_value))
        if user_id is None:
            return None
        parsed.append(user_id)
    return np.asarray(parsed, dtype=object)


def _recover_order_from_paths(paths: np.ndarray) -> np.ndarray | None:
    parsed: list[int] = []
    for path_value in paths.tolist():
        order_id = _parse_order_from_path(str(path_value))
        if order_id is None:
            return None
        parsed.append(int(order_id))
    return np.asarray(parsed, dtype=np.int64)


def _safe_np_load(path: Path) -> np.lib.npyio.NpzFile:
    return np.load(path, allow_pickle=False)


def load_embedding_npz(path: str | Path, split: str) -> LoadedEmbeddingSplit:
    npz_path = Path(path)
    result = LoadedEmbeddingSplit(split=str(split), path=str(npz_path), exists=npz_path.exists())
    if not npz_path.exists():
        result.warnings.append(f"{split} embedding missing: {npz_path}")
        return result

    result.sha256 = sha256_file(npz_path)
    with _safe_np_load(npz_path) as data:
        result.loaded_npz_keys = list(data.files)

        embedding_key = _pick_key(data, EMBEDDING_KEYS)
        result.detected_embedding_key = embedding_key
        if embedding_key is None:
            result.missing_fields.append("embeddings")
            result.warnings.append(f"{split} embeddings key not found")
            return result
        embeddings = np.asarray(data[embedding_key], dtype=np.float32)
        if embeddings.ndim != 2:
            result.warnings.append(f"{split} embeddings are not 2-D: shape={embeddings.shape}")
            return result
        result.embeddings = embeddings

        user_key = _pick_key(data, USER_ID_KEYS)
        result.detected_user_key = user_key
        if user_key is not None:
            result.user_ids = _normalize_string_array(data[user_key])
            result.has_user_ids = True
        else:
            result.missing_fields.append("user_ids")

        path_key = _pick_key(data, PATH_KEYS)
        result.detected_path_key = path_key
        if path_key is not None:
            result.paths = _normalize_string_array(data[path_key])
            result.has_paths = True
        else:
            result.missing_fields.append("paths")

        order_key = _pick_key(data, ORDER_KEYS)
        result.detected_order_key = order_key
        if order_key is not None:
            result.order_ids = _normalize_int_array(data[order_key])
            result.has_order = True
        else:
            result.missing_fields.append("order")

    if result.user_ids is None and result.paths is not None:
        recovered_user_ids = _recover_user_ids_from_paths(result.paths)
        if recovered_user_ids is not None:
            result.user_ids = recovered_user_ids
            result.has_user_ids = True
            result.recovered_from_path.append("user_ids")
        else:
            result.warnings.append(f"{split} user_ids could not be recovered from paths")

    if result.order_ids is None and result.paths is not None:
        recovered_order_ids = _recover_order_from_paths(result.paths)
        if recovered_order_ids is not None:
            result.order_ids = recovered_order_ids
            result.has_order = True
            result.recovered_from_path.append("order")
        else:
            result.warnings.append(f"{split} order ids could not be recovered from paths")

    if result.paths is None and result.embeddings is not None:
        result.paths = np.asarray(["" for _ in range(result.embeddings.shape[0])], dtype=object)

    if result.order_ids is None and result.embeddings is not None:
        result.order_ids = np.arange(result.embeddings.shape[0], dtype=np.int64)

    return result


def split_summary_payload(split_data: LoadedEmbeddingSplit) -> dict[str, Any]:
    return {
        "split": split_data.split,
        "path": split_data.path,
        "exists": split_data.exists,
        "sha256": split_data.sha256,
        "loaded_npz_keys": split_data.loaded_npz_keys,
        "has_paths": split_data.has_paths,
        "has_user_ids": split_data.has_user_ids,
        "has_order": split_data.has_order,
        "detected_embedding_key": split_data.detected_embedding_key,
        "detected_user_key": split_data.detected_user_key,
        "detected_path_key": split_data.detected_path_key,
        "detected_order_key": split_data.detected_order_key,
        "train_num_samples" if split_data.split == "train" else "test_num_samples": split_data.num_samples,
        "train_num_users" if split_data.split == "train" else "test_num_users": split_data.num_users,
        "embedding_dim": split_data.embedding_dim,
        "missing_fields": split_data.missing_fields,
        "recovered_from_path": split_data.recovered_from_path,
        "warnings": split_data.warnings,
    }

