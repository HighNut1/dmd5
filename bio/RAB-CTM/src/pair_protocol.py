from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class EmbeddingSet:
    name: str
    path: Path
    hard_pm1: np.ndarray
    z: np.ndarray | None
    labels: np.ndarray
    user_ids: np.ndarray
    impression_ids: np.ndarray
    image_paths: np.ndarray
    variants: np.ndarray
    grouped: dict[str, list[int]]
    audit: dict[str, Any]

    @property
    def num_samples(self) -> int:
        return int(self.hard_pm1.shape[0])

    @property
    def num_bits(self) -> int:
        return int(self.hard_pm1.shape[1])


def pick_first_key(keys: list[str], candidates: list[str]) -> str | None:
    key_set = set(keys)
    for candidate in candidates:
        if candidate in key_set:
            return candidate
    return None


def normalize_hard(raw: np.ndarray) -> tuple[np.ndarray, str]:
    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D binary/prebinary array, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"unsupported binary dtype {arr.dtype}")
    mn = float(np.nanmin(arr))
    mx = float(np.nanmax(arr))
    if mn >= 0.0 and mx <= 1.0:
        return np.where(arr > 0, 1, -1).astype(np.int8), "{0,1}->pm1"
    return np.where(arr >= 0.0, 1, -1).astype(np.int8), "sign(x>=0)->pm1"


def load_embedding_set(path: str | Path, name: str) -> EmbeddingSet:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        z_key = pick_first_key(keys, ["z_prebinary", "z_global", "embeddings", "norm_embeddings"])
        hard_key = pick_first_key(keys, ["hard_binary", "hard_global", "binary"])
        labels_key = pick_first_key(keys, ["labels", "label"])
        user_key = pick_first_key(keys, ["user_ids", "user_id", "finger_ids", "finger_id", "labels"])
        impression_key = pick_first_key(keys, ["impression_ids", "impression_id", "impressions"])
        path_key = pick_first_key(keys, ["image_paths", "paths", "filenames", "filename"])
        variant_key = pick_first_key(keys, ["variants", "variant"])
        z = np.asarray(data[z_key], dtype=np.float32) if z_key else None
        if hard_key:
            hard_pm1, hard_mode = normalize_hard(np.asarray(data[hard_key]))
        elif z is not None:
            hard_pm1, hard_mode = normalize_hard(z)
        else:
            raise ValueError(f"{path} has no usable binary/prebinary field; keys={keys}")
        labels = np.asarray(data[labels_key]) if labels_key else np.arange(hard_pm1.shape[0], dtype=np.int64)
        user_ids = np.asarray(data[user_key]).astype(str) if user_key else labels.astype(str)
        if impression_key:
            impression_ids = np.asarray(data[impression_key], dtype=np.int64)
        else:
            impression_ids = np.arange(hard_pm1.shape[0], dtype=np.int64)
        image_paths = np.asarray(data[path_key]).astype(str) if path_key else np.asarray([f"{name}_{i}" for i in range(hard_pm1.shape[0])])
        variants = np.asarray(data[variant_key]).astype(str) if variant_key else np.asarray([""] * hard_pm1.shape[0])

    order = sorted(range(hard_pm1.shape[0]), key=lambda idx: (str(user_ids[idx]), int(impression_ids[idx]), str(variants[idx]), str(image_paths[idx])))
    order_arr = np.asarray(order, dtype=np.int64)
    hard_pm1 = hard_pm1[order_arr]
    z = None if z is None else z[order_arr]
    labels = labels[order_arr]
    user_ids = user_ids[order_arr]
    impression_ids = impression_ids[order_arr]
    image_paths = image_paths[order_arr]
    variants = variants[order_arr]
    grouped: dict[str, list[int]] = {}
    for idx, user_id in enumerate(user_ids.tolist()):
        grouped.setdefault(str(user_id), []).append(int(idx))
    grouped = {user: indices for user, indices in sorted(grouped.items()) if len(indices) >= 2}
    audit = {
        "path": str(path),
        "exists": path.exists(),
        "npz_keys": keys,
        "z_field": z_key,
        "hard_field": hard_key,
        "hard_mode": hard_mode,
        "labels_field": labels_key,
        "user_field": user_key,
        "impression_field": impression_key,
        "image_path_field": path_key,
        "samples": int(hard_pm1.shape[0]),
        "users": int(len(grouped)),
        "bits": int(hard_pm1.shape[1]),
        "z_available": z is not None,
        "sample_count_by_user": {str(user): int(len(indices)) for user, indices in grouped.items()},
    }
    return EmbeddingSet(name, path, hard_pm1, z, labels, user_ids, impression_ids, image_paths, variants, grouped, audit)


def build_protocol_pairs(source: EmbeddingSet, impostor_sample_per_user: int | None = None, seed: int = 20260520) -> dict[str, Any]:
    genuine_left: list[int] = []
    genuine_right: list[int] = []
    genuine_ids: list[str] = []
    impostor_left: list[int] = []
    impostor_right: list[int] = []
    impostor_ids: list[str] = []
    rng = np.random.default_rng(int(seed))
    users = sorted(source.grouped)
    for user in users:
        indices = source.grouped[user]
        enroll = int(indices[0])
        tail = np.asarray(indices[1:], dtype=np.int64)
        for idx in tail.tolist():
            genuine_left.append(enroll)
            genuine_right.append(int(idx))
            genuine_ids.append(f"genuine::{user}::{enroll}->{int(idx)}")
        attack_chunks = [np.asarray(source.grouped[other][1:], dtype=np.int64) for other in users if other != user]
        attack = np.concatenate(attack_chunks).astype(np.int64, copy=False) if attack_chunks else np.asarray([], dtype=np.int64)
        if impostor_sample_per_user is not None and attack.size > int(impostor_sample_per_user):
            attack = np.sort(rng.choice(attack, size=int(impostor_sample_per_user), replace=False))
        for idx in attack.tolist():
            impostor_left.append(enroll)
            impostor_right.append(int(idx))
            impostor_ids.append(f"impostor::{user}::{enroll}->{int(idx)}")
    return {
        "genuine_left": np.asarray(genuine_left, dtype=np.int64),
        "genuine_right": np.asarray(genuine_right, dtype=np.int64),
        "genuine_pair_ids": genuine_ids,
        "impostor_left": np.asarray(impostor_left, dtype=np.int64),
        "impostor_right": np.asarray(impostor_right, dtype=np.int64),
        "impostor_pair_ids": impostor_ids,
    }


def subset_embedding(source: EmbeddingSet, indices: np.ndarray, name: str) -> EmbeddingSet:
    indices = np.asarray(indices, dtype=np.int64)
    hard = source.hard_pm1[indices]
    z = None if source.z is None else source.z[indices]
    labels = source.labels[indices]
    user_ids = source.user_ids[indices]
    impression_ids = source.impression_ids[indices]
    paths = source.image_paths[indices]
    variants = source.variants[indices]
    grouped: dict[str, list[int]] = {}
    for local_idx, user in enumerate(user_ids.tolist()):
        grouped.setdefault(str(user), []).append(int(local_idx))
    return EmbeddingSet(
        name=name,
        path=source.path,
        hard_pm1=hard,
        z=z,
        labels=labels,
        user_ids=user_ids,
        impression_ids=impression_ids,
        image_paths=paths,
        variants=variants,
        grouped={u: v for u, v in sorted(grouped.items()) if len(v) >= 2},
        audit={**source.audit, "subset_from": source.name, "subset_samples": int(indices.size)},
    )

