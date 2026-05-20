from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from confidence_selector_utils import normalize_score


EPS = 1e-12


@dataclass(frozen=True)
class LoadedEmbedding:
    path: Path
    embeddings: np.ndarray
    labels: np.ndarray
    user_ids: np.ndarray
    impression_ids: np.ndarray
    image_paths: np.ndarray
    variants: np.ndarray


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    return obj


def _decode_array(values: np.ndarray | None, fallback_len: int, fallback_prefix: str) -> np.ndarray:
    if values is None:
        return np.asarray([f"{fallback_prefix}_{i:06d}" for i in range(fallback_len)], dtype=np.str_)
    return np.asarray(values).astype(np.str_, copy=False)


def load_embedding_npz(path: Path) -> LoadedEmbedding:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        n = int(embeddings.shape[0])
        labels = np.asarray(data["labels"]) if "labels" in data else np.arange(n, dtype=np.int64)
        user_ids = _decode_array(data["user_ids"] if "user_ids" in data else labels.astype(np.str_), n, "user")
        impression_ids = (
            np.asarray(data["impression_ids"], dtype=np.int64)
            if "impression_ids" in data
            else np.arange(n, dtype=np.int64)
        )
        if "image_paths" in data:
            image_paths = _decode_array(data["image_paths"], n, "path")
        elif "paths" in data:
            image_paths = _decode_array(data["paths"], n, "path")
        else:
            image_paths = np.asarray([f"{path}::row_{i:06d}" for i in range(n)], dtype=np.str_)
        variants = _decode_array(data["variants"] if "variants" in data else None, n, "variant")
    return LoadedEmbedding(
        path=path,
        embeddings=embeddings,
        labels=labels,
        user_ids=user_ids,
        impression_ids=impression_ids,
        image_paths=image_paths,
        variants=variants,
    )


def compute_confidence_mean_reliability(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return normalize_score(np.mean(np.abs(embeddings), axis=0))


def random_reliability(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return normalize_score(rng.random(int(dim), dtype=np.float32))


def shuffled_reliability(base_reliability: np.ndarray, seed: int) -> np.ndarray:
    base = np.asarray(base_reliability, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(base.size)
    return base[perm].astype(np.float32, copy=False)


def inverted_reliability(base_reliability: np.ndarray) -> np.ndarray:
    base = normalize_score(np.asarray(base_reliability, dtype=np.float32))
    return (1.0 - base).astype(np.float32, copy=False)


def constant_reliability(dim: int) -> np.ndarray:
    return np.ones(int(dim), dtype=np.float32)


def vector_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and sorted_arr[end] == sorted_arr[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1)
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.size != b.size or a.size == 0:
        raise ValueError("rank_correlation expects equal non-empty vectors")
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    if float(np.std(ra)) < EPS or float(np.std(rb)) < EPS:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def to_json_text(obj: Any) -> str:
    return json.dumps(json_safe(obj), ensure_ascii=False, indent=2) + "\n"
