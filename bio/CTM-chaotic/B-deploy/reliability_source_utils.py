from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from confidence_selector_utils import normalize_score


EPS = 1e-6


@dataclass(frozen=True)
class LoadedEmbedding:
    path: Path
    embeddings: np.ndarray
    labels: np.ndarray
    user_ids: np.ndarray
    impression_ids: np.ndarray
    image_paths: np.ndarray
    variants: np.ndarray


@dataclass(frozen=True)
class ReliabilityBundle:
    source: str
    mode: str
    alpha_var: float | None
    reliability: np.ndarray
    path: str
    uses_test_global_reliability: bool
    uses_enrollment_only: bool
    deploy_allowed: bool
    num_samples: int
    num_users: int
    train_test_path_overlap: int
    train_test_user_overlap: int
    leakage_status: str
    notes: str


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


def stable_seed(*items: Any) -> int:
    import hashlib

    payload = json.dumps(items, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="big", signed=False)


def _decode_array(values: np.ndarray, fallback_len: int, fallback_prefix: str) -> np.ndarray:
    if values is None:
        return np.asarray([f"{fallback_prefix}_{i:06d}" for i in range(fallback_len)], dtype=np.str_)
    arr = np.asarray(values)
    return arr.astype(np.str_, copy=False)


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


def compute_reliability_from_embeddings(
    embeddings: np.ndarray,
    mode: str,
    alpha_var: float | None = None,
) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    abs_embeddings = np.abs(embeddings)
    mode = str(mode)
    if mode == "confidence_median":
        return normalize_score(np.median(abs_embeddings, axis=0))
    if mode == "confidence_mean":
        return normalize_score(np.mean(abs_embeddings, axis=0))
    if mode == "hybrid_conf_var":
        binary = (embeddings >= 0.0).astype(np.float32, copy=False)
        p = np.mean(binary, axis=0)
        conf = normalize_score(np.median(abs_embeddings, axis=0))
        bit_variance = normalize_score(4.0 * p * (1.0 - p))
        return normalize_score(conf + float(alpha_var if alpha_var is not None else 0.1) * bit_variance)
    raise ValueError(f"unsupported reliability mode: {mode}")


def enrollment_indices(user_ids: Iterable[Any], impression_ids: Iterable[Any]) -> np.ndarray:
    best: dict[str, tuple[int, int]] = {}
    for idx, (user_id, impression_id) in enumerate(zip(user_ids, impression_ids)):
        key = str(user_id)
        impression = int(impression_id)
        current = best.get(key)
        if current is None or (impression, idx) < current:
            best[key] = (impression, idx)
    return np.asarray([idx for _, idx in sorted(best.values())], dtype=np.int64)


def find_train_embedding(test_path: Path, extra_roots: list[Path]) -> tuple[Path | None, list[str]]:
    test_path = Path(test_path)
    searched: list[str] = []
    same_dir_names = ("train_embeddings.npz", "train_embedding.npz", "train.npz", "embeddings_train.npz")
    for name in same_dir_names:
        candidate = test_path.parent / name
        searched.append(str(candidate))
        if candidate.exists():
            return candidate, searched

    keywords = ("iter2", "mix", "train")
    for root in extra_roots:
        root = Path(root)
        searched.append(str(root))
        if not root.exists():
            continue
        candidates: list[Path] = []
        for path in root.rglob("*.npz"):
            text = str(path).lower()
            if all(keyword in text for keyword in keywords):
                candidates.append(path)
        exact = [path for path in candidates if path.parent.name == test_path.parent.name]
        if exact:
            return sorted(exact)[0], searched
        if candidates:
            return sorted(candidates)[0], searched
    return None, searched


def overlap_count(left: Iterable[Any], right: Iterable[Any]) -> int:
    return len(set(str(v) for v in left).intersection(str(v) for v in right))


def make_bundle(
    source: str,
    mode: str,
    alpha_var: float | None,
    reliability: np.ndarray,
    path: str,
    uses_test_global_reliability: bool,
    uses_enrollment_only: bool,
    deploy_allowed: bool,
    num_samples: int,
    num_users: int,
    train_test_path_overlap: int,
    train_test_user_overlap: int,
    leakage_status: str,
    notes: str,
) -> ReliabilityBundle:
    return ReliabilityBundle(
        source=str(source),
        mode=str(mode),
        alpha_var=alpha_var,
        reliability=np.asarray(reliability, dtype=np.float32),
        path=str(path),
        uses_test_global_reliability=bool(uses_test_global_reliability),
        uses_enrollment_only=bool(uses_enrollment_only),
        deploy_allowed=bool(deploy_allowed),
        num_samples=int(num_samples),
        num_users=int(num_users),
        train_test_path_overlap=int(train_test_path_overlap),
        train_test_user_overlap=int(train_test_user_overlap),
        leakage_status=str(leakage_status),
        notes=str(notes),
    )


def bundle_metadata(bundle: ReliabilityBundle) -> dict[str, Any]:
    rel = np.asarray(bundle.reliability, dtype=np.float32)
    return {
        "reliability_source": bundle.source,
        "reliability_source_path": bundle.path,
        "reliability_mode": bundle.mode,
        "alpha_var": bundle.alpha_var,
        "uses_test_global_reliability": bundle.uses_test_global_reliability,
        "uses_enrollment_only": bundle.uses_enrollment_only,
        "deploy_allowed": bundle.deploy_allowed,
        "num_reliability_samples": bundle.num_samples,
        "num_reliability_users": bundle.num_users,
        "train_test_path_overlap": bundle.train_test_path_overlap,
        "train_test_user_overlap": bundle.train_test_user_overlap,
        "reliability_leakage_status": bundle.leakage_status,
        "reliability_mean": float(np.mean(rel)),
        "reliability_std": float(np.std(rel)),
        "reliability_min": float(np.min(rel)),
        "reliability_max": float(np.max(rel)),
        "notes": bundle.notes,
    }


def random_reliability(dim: int, seed: int = 20260504) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return normalize_score(rng.random(int(dim), dtype=np.float32))

