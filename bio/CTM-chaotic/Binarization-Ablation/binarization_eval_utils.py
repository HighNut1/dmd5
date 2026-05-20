from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import auc, roc_curve

from distance_utils import hamming_distance


EPS = 1e-6
CONFIDENCE_POWER = 2.0
PAIR_SAMPLE_SEED = 20260504
MAX_IMPOSTOR_PAIRS = 200000


@dataclass(frozen=True)
class Record:
    index: int
    user_id: str
    impression_id: int
    image_path: str
    variant: str
    label: int


@dataclass
class EmbeddingSource:
    name: str
    path: Path
    embeddings: np.ndarray
    labels: np.ndarray
    binary: np.ndarray
    raw_confidence: np.ndarray
    normalized_confidence: np.ndarray
    powered_confidence: np.ndarray
    records: list[Record]
    grouped: dict[str, list[int]]
    attack_probe_indices: dict[str, np.ndarray]

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def users(self) -> list[str]:
        return list(self.grouped.keys())


def assert_inside_root(root: Path, path: Path) -> None:
    root_resolved = Path(root).resolve()
    path_resolved = Path(path).resolve()
    if path_resolved != root_resolved and root_resolved not in path_resolved.parents:
        raise RuntimeError(f"refusing to write outside {root_resolved}: {path_resolved}")


def ensure_dirs(root: Path, *paths: Path) -> None:
    for path in paths:
        assert_inside_root(root, path)
        path.mkdir(parents=True, exist_ok=True)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def write_json(root: Path, path: Path, payload: Any) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(root: Path, path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: list[str] = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        fieldnames = seen
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sanitize_confidence(confidence: np.ndarray) -> np.ndarray:
    confidence = np.abs(np.asarray(confidence, dtype=np.float32))
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, a_min=EPS, a_max=None)
    confidence = confidence / (np.mean(confidence, axis=1, keepdims=True) + EPS)
    return np.clip(confidence, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def load_embedding_source(name: str, path: Path) -> EmbeddingSource:
    with np.load(Path(path), allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        labels = data["labels"] if "labels" in data else np.arange(embeddings.shape[0], dtype=np.int64)
        user_ids = data["user_ids"] if "user_ids" in data else labels.astype(np.str_)
        impression_ids = data["impression_ids"] if "impression_ids" in data else np.arange(embeddings.shape[0], dtype=np.int32)
        paths = data["image_paths"] if "image_paths" in data else data["paths"]
        variants = data["variants"] if "variants" in data else np.asarray([""] * embeddings.shape[0], dtype=np.str_)

    order = sorted(
        range(int(embeddings.shape[0])),
        key=lambda idx: (str(user_ids[idx]), int(impression_ids[idx]), str(paths[idx])),
    )
    embeddings = embeddings[order].astype(np.float32, copy=False)
    labels_sorted = np.asarray(labels)[order]
    binary = (embeddings >= 0.0).astype(np.uint8, copy=False)
    raw_confidence = np.clip(np.abs(embeddings).astype(np.float32, copy=False), a_min=EPS, a_max=None)
    normalized_confidence = sanitize_confidence(raw_confidence)
    powered_confidence = np.power(normalized_confidence, CONFIDENCE_POWER).astype(np.float32, copy=False)

    records: list[Record] = []
    grouped: dict[str, list[int]] = {}
    for new_index, old_index in enumerate(order):
        user_id = str(user_ids[old_index])
        label_value = labels[old_index]
        record = Record(
            index=int(new_index),
            user_id=user_id,
            impression_id=int(impression_ids[old_index]),
            image_path=str(paths[old_index]),
            variant=str(variants[old_index]),
            label=int(label_value) if str(label_value).lstrip("-").isdigit() else int(new_index),
        )
        records.append(record)
        grouped.setdefault(user_id, []).append(int(new_index))

    grouped = {
        user_id: sorted(indices, key=lambda item: records[item].impression_id)
        for user_id, indices in sorted(grouped.items())
        if len(indices) >= 2
    }
    all_probe_by_user = {user_id: np.asarray(indices[1:], dtype=np.int64) for user_id, indices in grouped.items()}
    attack_probe_indices: dict[str, np.ndarray] = {}
    for target_user in grouped:
        chunks = [probe_indices for user_id, probe_indices in all_probe_by_user.items() if user_id != target_user]
        attack_probe_indices[target_user] = (
            np.concatenate(chunks).astype(np.int64, copy=False) if chunks else np.asarray([], dtype=np.int64)
        )

    return EmbeddingSource(
        name=name,
        path=Path(path),
        embeddings=embeddings,
        labels=labels_sorted,
        binary=binary,
        raw_confidence=raw_confidence,
        normalized_confidence=normalized_confidence,
        powered_confidence=powered_confidence,
        records=records,
        grouped=grouped,
        attack_probe_indices=attack_probe_indices,
    )


def summarize_values(values: np.ndarray) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return {"mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan, "median": math.nan, "num": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "num": int(arr.size),
    }


def compute_roc_eer_auc(positive_distances: np.ndarray, negative_distances: np.ndarray) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}
    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"eer": float(fpr[idx]), "auc": float(auc(fpr, tpr)), "eer_threshold": float(-thresholds[idx])}


def compare_distance_sets(positive: np.ndarray, negative: np.ndarray, negative_name: str = "impostor") -> dict[str, Any]:
    roc = compute_roc_eer_auc(positive, negative)
    positive = np.asarray(positive, dtype=np.float32)
    negative = np.asarray(negative, dtype=np.float32)
    return {
        "positive": summarize_values(positive),
        negative_name: summarize_values(negative),
        "eer": float(roc["eer"]),
        "auc": float(roc["auc"]),
        "eer_threshold": float(roc["eer_threshold"]),
        "margin": float(np.mean(negative) - np.mean(positive)) if positive.size and negative.size else math.nan,
    }


def distance_distribution_stats(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float]:
    g = np.asarray(genuine, dtype=np.float32)
    i = np.asarray(impostor, dtype=np.float32)
    return {
        "genuine_mean": float(np.mean(g)),
        "genuine_std": float(np.std(g)),
        "genuine_min": float(np.min(g)),
        "genuine_max": float(np.max(g)),
        "genuine_p50": float(np.quantile(g, 0.50)),
        "genuine_p75": float(np.quantile(g, 0.75)),
        "genuine_p90": float(np.quantile(g, 0.90)),
        "genuine_p95": float(np.quantile(g, 0.95)),
        "genuine_p99": float(np.quantile(g, 0.99)),
        "impostor_mean": float(np.mean(i)),
        "impostor_std": float(np.std(i)),
        "impostor_min": float(np.min(i)),
        "impostor_max": float(np.max(i)),
        "impostor_p1": float(np.quantile(i, 0.01)),
        "impostor_p5": float(np.quantile(i, 0.05)),
        "impostor_p10": float(np.quantile(i, 0.10)),
        "impostor_p25": float(np.quantile(i, 0.25)),
        "impostor_p50": float(np.quantile(i, 0.50)),
        "gap": float(np.mean(i) - np.mean(g)),
        "overlap_proxy": float(np.quantile(g, 0.95) - np.quantile(i, 0.05)),
    }


def metric_row_from_distances(genuine: np.ndarray, impostor: np.ndarray, prefix: str = "") -> dict[str, float]:
    comp = compare_distance_sets(genuine, impostor, negative_name="impostor")
    stem = f"{prefix}_" if prefix else ""
    return {
        f"{stem}genuine_mean": float(comp["positive"]["mean"]),
        f"{stem}impostor_mean": float(comp["impostor"]["mean"]),
        f"{stem}gap": float(comp["impostor"]["mean"] - comp["positive"]["mean"]),
        f"{stem}eer": float(comp["eer"]),
        f"{stem}auc": float(comp["auc"]),
        f"{stem}genuine_p50": float(np.quantile(genuine, 0.50)),
        f"{stem}genuine_p90": float(np.quantile(genuine, 0.90)),
        f"{stem}genuine_p95": float(np.quantile(genuine, 0.95)),
        f"{stem}impostor_p1": float(np.quantile(impostor, 0.01)),
        f"{stem}impostor_p5": float(np.quantile(impostor, 0.05)),
        f"{stem}impostor_p10": float(np.quantile(impostor, 0.10)),
    }


def collect_protocol_distances(
    source: EmbeddingSource,
    template: np.ndarray,
    distance_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    genuine: list[np.ndarray] = []
    impostor: list[np.ndarray] = []
    for target_user, indices in source.grouped.items():
        enroll_index = indices[0]
        tail = np.asarray(indices[1:], dtype=np.int64)
        if tail.size:
            genuine.append(distance_fn(template[enroll_index], template[tail]))
        attack = source.attack_probe_indices[target_user]
        if attack.size:
            impostor.append(distance_fn(template[enroll_index], template[attack]))
    return (
        np.concatenate(genuine).astype(np.float32, copy=False),
        np.concatenate(impostor).astype(np.float32, copy=False),
    )


def compute_full1024_hard_binary(source: EmbeddingSource) -> dict[str, Any]:
    genuine, impostor = collect_protocol_distances(source, source.binary, hamming_distance)
    row = metric_row_from_distances(genuine, impostor)
    row.update(
        {
            "full1024_genuine_mean": row["genuine_mean"],
            "full1024_impostor_mean": row["impostor_mean"],
            "full1024_gap": row["gap"],
            "full1024_eer": row["eer"],
            "full1024_auc": row["auc"],
            "distances": {"genuine": genuine, "impostor": impostor},
        }
    )
    return row


def l2_normalize_per_sample(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return (arr / (np.linalg.norm(arr, axis=1, keepdims=True) + EPS)).astype(np.float32, copy=False)


def mean_std_normalize_per_dimension(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) - mean[None, :]) / (std[None, :] + EPS)).astype(np.float32, copy=False)


def apply_feature_normalization(
    test_embeddings: np.ndarray,
    train_embeddings: np.ndarray,
    method: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    method = str(method)
    if method == "none":
        return np.asarray(test_embeddings, dtype=np.float32), {"method": method}
    if method == "l2_normalize_per_sample":
        return l2_normalize_per_sample(test_embeddings), {"method": method}
    if method == "mean_std_normalize_per_dimension":
        mean = np.mean(np.asarray(train_embeddings, dtype=np.float32), axis=0)
        std = np.std(np.asarray(train_embeddings, dtype=np.float32), axis=0)
        return mean_std_normalize_per_dimension(test_embeddings, mean, std), {
            "method": method,
            "train_mean_mean": float(np.mean(mean)),
            "train_std_mean": float(np.mean(std)),
        }
    raise ValueError(f"unsupported feature normalization: {method}")


def _sample_impostor_pairs(user_ids: np.ndarray, max_impostor_pairs: int, sample_seed: int) -> np.ndarray:
    n = int(user_ids.shape[0])
    if max_impostor_pairs <= 0 or n <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    rng = np.random.default_rng(int(sample_seed))
    pairs: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(int(max_impostor_pairs) * 20, 5000)
    while len(pairs) < int(max_impostor_pairs) and attempts < max_attempts:
        left = int(rng.integers(0, n))
        right = int(rng.integers(0, n - 1))
        if right >= left:
            right += 1
        if str(user_ids[left]) == str(user_ids[right]):
            attempts += 1
            continue
        a, b = (left, right) if left < right else (right, left)
        pairs.add((a, b))
        attempts += 1
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(sorted(pairs), dtype=np.int64)


def _compute_genuine_flip_rates(binary: np.ndarray, grouped: dict[str, list[int]], sample_seed: int) -> tuple[np.ndarray, int]:
    del sample_seed
    dim = int(binary.shape[1])
    diff_sum = np.zeros(dim, dtype=np.float64)
    pair_count = 0
    for user_id in sorted(grouped):
        indices = np.asarray(grouped[user_id], dtype=np.int64)
        if indices.size < 2:
            continue
        pairs = list(combinations(indices.tolist(), 2))
        if not pairs:
            continue
        left = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
        right = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
        diff_sum += np.sum(binary[left] != binary[right], axis=0, dtype=np.float64)
        pair_count += int(left.size)
    if pair_count == 0:
        return np.zeros(dim, dtype=np.float64), 0
    return diff_sum / float(pair_count), int(pair_count)


def _compute_impostor_diff_rates(binary: np.ndarray, user_ids: np.ndarray, max_impostor_pairs: int, sample_seed: int) -> tuple[np.ndarray, int]:
    pairs = _sample_impostor_pairs(user_ids, max_impostor_pairs=max_impostor_pairs, sample_seed=sample_seed)
    dim = int(binary.shape[1])
    if pairs.size == 0:
        return np.zeros(dim, dtype=np.float64), 0
    diff_sum = np.zeros(dim, dtype=np.float64)
    for start in range(0, int(pairs.shape[0]), 4096):
        batch = pairs[start : start + 4096]
        diff_sum += np.sum(binary[batch[:, 0]] != binary[batch[:, 1]], axis=0, dtype=np.float64)
    return diff_sum / float(pairs.shape[0]), int(pairs.shape[0])


def compute_bit_quality_profile(
    source: EmbeddingSource,
    dataset_name: str,
    max_impostor_pairs: int = MAX_IMPOSTOR_PAIRS,
    sample_seed: int = PAIR_SAMPLE_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    embeddings = np.asarray(source.embeddings, dtype=np.float32)
    binary = np.asarray(source.binary, dtype=np.uint8)
    confidence = np.abs(embeddings).astype(np.float32, copy=False)
    positive_ratio = np.mean(binary, axis=0).astype(np.float64, copy=False)
    binary_variance = (positive_ratio * (1.0 - positive_ratio)).astype(np.float64, copy=False)
    bit_balance_score = (1.0 - np.abs(positive_ratio - 0.5) * 2.0).astype(np.float64, copy=False)
    confidence_mean = np.mean(confidence, axis=0).astype(np.float64, copy=False)
    confidence_median = np.median(confidence, axis=0).astype(np.float64, copy=False)
    confidence_std = np.std(confidence, axis=0).astype(np.float64, copy=False)

    genuine_flip, genuine_pair_count = _compute_genuine_flip_rates(binary, source.grouped, sample_seed=sample_seed)
    impostor_diff, impostor_pair_count = _compute_impostor_diff_rates(
        binary,
        user_ids=np.asarray([record.user_id for record in source.records], dtype=np.str_),
        max_impostor_pairs=max_impostor_pairs,
        sample_seed=sample_seed,
    )

    rows: list[dict[str, Any]] = []
    for bit_index in range(int(embeddings.shape[1])):
        flip = float(genuine_flip[bit_index])
        diff = float(impostor_diff[bit_index])
        rows.append(
            {
                "bit_index": int(bit_index),
                f"{dataset_name}_confidence_mean": float(confidence_mean[bit_index]),
                f"{dataset_name}_confidence_median": float(confidence_median[bit_index]),
                f"{dataset_name}_confidence_std": float(confidence_std[bit_index]),
                f"{dataset_name}_positive_ratio": float(positive_ratio[bit_index]),
                f"{dataset_name}_bit_variance": float(binary_variance[bit_index]),
                f"{dataset_name}_bit_balance_score": float(bit_balance_score[bit_index]),
                f"{dataset_name}_genuine_flip_rate": flip,
                f"{dataset_name}_genuine_stability": float(1.0 - flip),
                f"{dataset_name}_impostor_diff_rate": diff,
                f"{dataset_name}_impostor_similarity_rate": float(1.0 - diff),
                f"{dataset_name}_stable_discriminative_score": float(diff - flip),
            }
        )
    meta = {
        "dataset_name": str(dataset_name),
        "num_samples": int(embeddings.shape[0]),
        "num_users": int(len(source.grouped)),
        "genuine_pair_count": int(genuine_pair_count),
        "impostor_pair_count": int(impostor_pair_count),
        "max_impostor_pairs": int(max_impostor_pairs),
        "sample_seed": int(sample_seed),
    }
    return rows, meta


def arrays_from_rows(profile_rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = [key for key in profile_rows[0].keys() if key != "bit_index"]
    out = {"bit_index": np.asarray([int(row["bit_index"]) for row in profile_rows], dtype=np.float64)}
    for key in keys:
        out[key] = np.asarray([float(row.get(key, math.nan)) for row in profile_rows], dtype=np.float64)
    return out
