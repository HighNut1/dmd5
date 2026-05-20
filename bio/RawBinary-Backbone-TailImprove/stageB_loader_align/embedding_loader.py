from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


EMBEDDING_KEYS = ("embeddings", "embedding", "features", "raw_embeddings", "X", "norm_embeddings")
USER_ID_KEYS = ("user_ids", "user_id", "labels", "label", "y", "ids")
PATH_KEYS = ("paths", "image_paths", "files", "file_paths")
ORDER_KEYS = ("orders", "order", "impression_ids", "impression_id")
VARIANT_KEYS = ("variants", "variant")


@dataclass
class LoadedEmbeddingSplit:
    split: str
    path: str
    exists: bool
    embeddings: np.ndarray | None = None
    user_ids: np.ndarray | None = None
    paths: np.ndarray | None = None
    order_ids: np.ndarray | None = None
    variants: np.ndarray | None = None
    npz_keys: list[str] = field(default_factory=list)
    has_paths: bool = False
    has_user_ids: bool = False
    has_order: bool = False
    detected_embedding_key: str | None = None
    detected_user_key: str | None = None
    detected_path_key: str | None = None
    detected_order_key: str | None = None
    detected_variant_key: str | None = None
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


def parse_user_id_from_path(path_value: str) -> str | None:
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


def parse_order_from_path(path_value: str) -> int | None:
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


def parse_variant_from_path(path_value: str) -> str:
    stem = Path(path_value).stem
    parts = stem.split("_")
    return "_".join(parts[2:]) if len(parts) > 2 else ""


def _recover_user_ids_from_paths(paths: np.ndarray) -> np.ndarray | None:
    parsed: list[str] = []
    for path_value in np.asarray(paths).tolist():
        user_id = parse_user_id_from_path(str(path_value))
        if user_id is None:
            return None
        parsed.append(user_id)
    return np.asarray(parsed, dtype=object)


def _recover_order_ids_from_paths(paths: np.ndarray) -> np.ndarray | None:
    parsed: list[int] = []
    for path_value in np.asarray(paths).tolist():
        order_id = parse_order_from_path(str(path_value))
        if order_id is None:
            return None
        parsed.append(int(order_id))
    return np.asarray(parsed, dtype=np.int64)


def _recover_variants_from_paths(paths: np.ndarray) -> np.ndarray | None:
    parsed = [parse_variant_from_path(str(path_value)) for path_value in np.asarray(paths).tolist()]
    return np.asarray(parsed, dtype=object)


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

            variant_key = _pick_key(data, VARIANT_KEYS)
            result.detected_variant_key = variant_key
            if variant_key is not None:
                result.variants = _normalize_string_array(data[variant_key])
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

    if result.variants is None and result.paths is not None:
        result.variants = _recover_variants_from_paths(result.paths)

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


def build_npz_audit(split: LoadedEmbeddingSplit) -> dict[str, Any]:
    return {
        "split": split.split,
        "path": split.path,
        "exists": split.exists,
        "load_status": split.load_status,
        "sha256": split.sha256,
        "npz_keys": split.npz_keys,
        "embedding_key": split.detected_embedding_key,
        "user_id_key": split.detected_user_key,
        "path_key": split.detected_path_key,
        "order_key": split.detected_order_key,
        "variant_key": split.detected_variant_key,
        "num_samples": split.num_samples,
        "num_users": split.num_users,
        "embedding_dim": split.embedding_dim,
        "path_examples": [] if split.paths is None else [str(item) for item in split.paths[:3].tolist()],
        "user_id_examples": [] if split.user_ids is None else [str(item) for item in split.user_ids[:3].tolist()],
        "order_examples": [] if split.order_ids is None else [int(item) for item in split.order_ids[:3].tolist()],
        "variant_examples": [] if split.variants is None else [str(item) for item in split.variants[:3].tolist()],
        "warnings": split.warnings,
    }

