from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch


EPS = 1e-6
EMBEDDING_KEYS = ("embeddings", "embedding", "features", "raw_embeddings", "X")
USER_ID_KEYS = ("user_ids", "user_id", "labels", "label", "y", "ids")
PATH_KEYS = ("paths", "image_paths", "files", "file_paths")
ORDER_KEYS = ("orders", "order", "impression_ids", "impression_id")
CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
UNKNOWN_SCORE_COLUMNS = [
    "method_id",
    "method_name",
    "method_family",
    "scenario",
    "score_type",
    "seed_id",
    "key_id",
    "enroll_user",
    "probe_user",
    "enroll_image",
    "probe_image",
    "label",
    "score",
    "distance_or_similarity",
    "threshold_source",
    "source_file",
    "notes",
]


def utc_now_iso() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def load_json(path: str | Path, default: Any | None = None) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        return default
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_text(path: str | Path, default: str = "") -> str:
    file_path = Path(path)
    if not file_path.exists():
        return default
    return file_path.read_text(encoding="utf-8")


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return value


def write_csv_rows(path: str | Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    file_path = Path(path)
    ensure_dir(file_path.parent)
    with file_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def write_json(path: str | Path, payload: Any) -> None:
    file_path = Path(path)
    ensure_dir(file_path.parent)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def to_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return float(default)
    if isinstance(value, (int, float, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return float(default)
    try:
        return float(text)
    except Exception:
        return float(default)


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "ok"}


def is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def basename_or_empty(path_value: Any) -> str:
    text = "" if path_value is None else str(path_value)
    return os.path.basename(text) if text else ""


def short_source_label(paths: list[str]) -> str:
    items = [basename_or_empty(path) for path in paths if path]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ",".join(items[:3])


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
    warnings: list[str] = field(default_factory=list)
    load_status: str = "missing"

    @property
    def num_samples(self) -> int:
        return 0 if self.embeddings is None else int(self.embeddings.shape[0])

    @property
    def embedding_dim(self) -> int:
        return 0 if self.embeddings is None else int(self.embeddings.shape[1])


@dataclass
class PreparedD4Source:
    binary: np.ndarray
    powered_confidence: np.ndarray
    grouped: dict[str, list[int]]
    attack_probe_indices: dict[str, np.ndarray]
    users: list[str]
    dim: int
    sorted_user_ids: np.ndarray
    sorted_paths: np.ndarray


@dataclass
class SelectedIndexPack:
    correct: dict[int, dict[str, np.ndarray]]
    revocation: dict[int, dict[str, np.ndarray]]
    unknown: dict[int, dict[str, np.ndarray]]


@dataclass
class MethodTarget:
    method_id: str
    method_name: str
    method_family: str
    stage: str
    metrics: dict[str, Any]
    manual_value: bool = False
    source_file: str = ""


@dataclass
class MethodAuditData:
    method_id: str
    method_name: str
    method_family: str
    source_mode: str
    source_files: list[str]
    score_direction: str = "distance"
    unknown_genuine_scores: np.ndarray | None = None
    unknown_impostor_scores: np.ndarray | None = None
    unknown_genuine_seed_ids: np.ndarray | None = None
    unknown_impostor_seed_ids: np.ndarray | None = None
    per_seed_unknown_eer: np.ndarray | None = None
    per_seed_unknown_eer_threshold: np.ndarray | None = None
    per_seed_stolen_eer: np.ndarray | None = None
    per_seed_stolen_eer_threshold: np.ndarray | None = None
    per_seed_unknown_genuine_accept_rate: np.ndarray | None = None
    per_seed_unknown_impostor_accept_rate: np.ndarray | None = None
    per_seed_unknown_all_accept_rate: np.ndarray | None = None
    tau_deploy: float = math.nan
    unknown_record_count: int = 0
    risk_candidate_rows: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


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


def load_embedding_npz(path: str | Path, split: str) -> LoadedEmbeddingSplit:
    npz_path = Path(path)
    result = LoadedEmbeddingSplit(split=str(split), path=str(npz_path), exists=npz_path.exists())
    if not npz_path.exists():
        result.warnings.append(f"{split} embedding missing: {npz_path}")
        return result
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            result.npz_keys = list(data.files)
            emb_key = _pick_key(data, EMBEDDING_KEYS)
            if emb_key is None:
                result.load_status = "failed"
                result.warnings.append(f"{split}: no embedding key found")
                return result
            result.embeddings = np.asarray(data[emb_key], dtype=np.float32)
            user_key = _pick_key(data, USER_ID_KEYS)
            if user_key is not None:
                result.user_ids = _normalize_string_array(data[user_key])
                result.has_user_ids = True
            path_key = _pick_key(data, PATH_KEYS)
            if path_key is not None:
                result.paths = _normalize_string_array(data[path_key])
                result.has_paths = True
            order_key = _pick_key(data, ORDER_KEYS)
            if order_key is not None:
                result.order_ids = _normalize_int_array(data[order_key])
                result.has_order = True
    except Exception as exc:
        result.load_status = "failed"
        result.warnings.append(f"{split}: npz load failed: {exc}")
        return result
    if result.user_ids is None and result.paths is not None:
        parsed_users = []
        for item in result.paths.tolist():
            user_id = _parse_user_id_from_path(str(item))
            if user_id is None:
                parsed_users = []
                break
            parsed_users.append(user_id)
        if parsed_users:
            result.user_ids = np.asarray(parsed_users, dtype=object)
            result.has_user_ids = True
    if result.order_ids is None and result.paths is not None:
        parsed_orders = []
        for item in result.paths.tolist():
            order_id = _parse_order_from_path(str(item))
            if order_id is None:
                parsed_orders = []
                break
            parsed_orders.append(order_id)
        if parsed_orders:
            result.order_ids = np.asarray(parsed_orders, dtype=np.int64)
            result.has_order = True
    if result.paths is None and result.embeddings is not None:
        result.paths = np.asarray(["" for _ in range(result.embeddings.shape[0])], dtype=object)
    if result.order_ids is None and result.embeddings is not None:
        result.order_ids = np.arange(result.embeddings.shape[0], dtype=np.int64)
    result.load_status = "ok" if result.embeddings is not None and result.user_ids is not None else "failed"
    return result


def hard_sign_binary(embeddings: np.ndarray) -> np.ndarray:
    return (np.asarray(embeddings, dtype=np.float32) >= 0.0).astype(np.uint8, copy=False)


def grouped_indices(split_data: LoadedEmbeddingSplit) -> OrderedDict[str, list[int]]:
    if split_data.user_ids is None:
        return OrderedDict()
    order_ids = split_data.order_ids if split_data.order_ids is not None else np.arange(split_data.num_samples, dtype=np.int64)
    paths = split_data.paths if split_data.paths is not None else np.asarray(["" for _ in range(split_data.num_samples)], dtype=object)
    grouped: dict[str, list[int]] = {}
    for idx, user_id in enumerate(np.asarray(split_data.user_ids).tolist()):
        grouped.setdefault(str(user_id), []).append(idx)
    ordered = OrderedDict()
    for user_id in sorted(grouped.keys()):
        ordered[user_id] = sorted(grouped[user_id], key=lambda idx: (int(order_ids[idx]), str(paths[idx]), int(idx)))
    return ordered


def pairwise_mismatch_rate(bits: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray) -> np.ndarray:
    if pair_a.size == 0:
        return np.zeros(bits.shape[1], dtype=np.float64)
    mismatch = bits[pair_a] != bits[pair_b]
    return np.mean(mismatch, axis=0, dtype=np.float64)


def build_pair_pack(split_data: LoadedEmbeddingSplit) -> dict[str, Any]:
    groups = grouped_indices(split_data)
    genuine_pairs: list[tuple[int, int]] = []
    impostor_pairs: list[tuple[int, int]] = []
    group_items = list(groups.items())
    for _, indices in group_items:
        for left in range(len(indices)):
            for right in range(left + 1, len(indices)):
                genuine_pairs.append((indices[left], indices[right]))
    for left in range(len(group_items)):
        _, left_indices = group_items[left]
        for right in range(left + 1, len(group_items)):
            _, right_indices = group_items[right]
            for idx_a in left_indices:
                for idx_b in right_indices:
                    impostor_pairs.append((idx_a, idx_b))
    genuine_arr = np.asarray(genuine_pairs, dtype=np.int32) if genuine_pairs else np.empty((0, 2), dtype=np.int32)
    impostor_arr = np.asarray(impostor_pairs, dtype=np.int32) if impostor_pairs else np.empty((0, 2), dtype=np.int32)
    return {
        "genuine": {
            "a": genuine_arr[:, 0] if genuine_arr.size else np.asarray([], dtype=np.int32),
            "b": genuine_arr[:, 1] if genuine_arr.size else np.asarray([], dtype=np.int32),
        },
        "impostor": {
            "a": impostor_arr[:, 0] if impostor_arr.size else np.asarray([], dtype=np.int32),
            "b": impostor_arr[:, 1] if impostor_arr.size else np.asarray([], dtype=np.int32),
        },
    }


def compute_exact_per_bit_quality(
    q_values: np.ndarray,
    hard_bits: np.ndarray,
    split_data: LoadedEmbeddingSplit,
) -> dict[str, np.ndarray]:
    q = np.asarray(q_values, dtype=np.float32)
    bits = np.asarray(hard_bits, dtype=np.uint8)
    groups = grouped_indices(split_data)
    abs_q = np.abs(q).astype(np.float64, copy=False)
    bit_mean = np.mean(bits, axis=0, dtype=np.float64)
    balance_error = np.abs(bit_mean - 0.5)
    near_zero_ratio_010 = np.mean(abs_q < 0.10, axis=0, dtype=np.float64)
    confidence_mean = np.mean(abs_q, axis=0, dtype=np.float64)
    dim = int(bits.shape[1])
    user_ones: list[np.ndarray] = []
    user_sizes: list[int] = []
    genuine_pairs_total = 0
    genuine_mismatch = np.zeros(dim, dtype=np.float64)
    for indices in groups.values():
        group_bits = bits[np.asarray(indices, dtype=np.int64)]
        n = int(group_bits.shape[0])
        if n < 2:
            continue
        ones = np.sum(group_bits, axis=0, dtype=np.float64)
        zeros = float(n) - ones
        user_ones.append(ones)
        user_sizes.append(n)
        genuine_mismatch += ones * zeros
        genuine_pairs_total += n * (n - 1) // 2
    genuine_flip = genuine_mismatch / float(genuine_pairs_total) if genuine_pairs_total > 0 else np.full(dim, np.nan, dtype=np.float64)
    impostor_pairs_total = 0
    impostor_mismatch = np.zeros(dim, dtype=np.float64)
    for left in range(len(user_ones)):
        ones_left = user_ones[left]
        n_left = int(user_sizes[left])
        zeros_left = float(n_left) - ones_left
        for right in range(left + 1, len(user_ones)):
            ones_right = user_ones[right]
            n_right = int(user_sizes[right])
            zeros_right = float(n_right) - ones_right
            impostor_mismatch += ones_left * zeros_right + zeros_left * ones_right
            impostor_pairs_total += n_left * n_right
    impostor_diff = impostor_mismatch / float(impostor_pairs_total) if impostor_pairs_total > 0 else np.full(dim, np.nan, dtype=np.float64)
    quality_gap = impostor_diff - genuine_flip
    return {
        "bit_mean": bit_mean,
        "bit_balance_error": balance_error,
        "near_zero_ratio_010": near_zero_ratio_010,
        "abs_confidence_mean": confidence_mean,
        "genuine_flip_rate": genuine_flip,
        "impostor_diff_rate": impostor_diff,
        "quality_gap": quality_gap,
    }


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.shape[0], dtype=np.float64)
    ranks[order] = np.arange(arr.shape[0], dtype=np.float64)
    return ranks / float(arr.shape[0] - 1)


def normalize_score(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-6:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


def compute_reliability_score(
    confidence_mean: np.ndarray,
    genuine_flip_rate: np.ndarray,
    *,
    w_conf: float = 0.3,
    w_stab: float = 0.7,
) -> np.ndarray:
    conf_rank = rank_percentile(np.asarray(confidence_mean, dtype=np.float64))
    stab_rank = rank_percentile(1.0 - np.asarray(genuine_flip_rate, dtype=np.float64))
    score = float(w_conf) * conf_rank + float(w_stab) * stab_rank
    return rank_percentile(score).astype(np.float32, copy=False)


def _canonical_item(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash_to_float_seed(*items: Any) -> float:
    payload = "||".join(_canonical_item(item) for item in items).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    seed = (value + 0.5) / float(1 << 128)
    return float(np.clip(seed, 1e-6, 1.0 - 1e-6))


def chebyshev_sequence(seed: float, length: int, order: int, burn_in: int) -> np.ndarray:
    x = 2.0 * float(np.clip(seed, 1e-6, 1.0 - 1e-6)) - 1.0
    x = float(np.clip(x, -1.0 + 1e-6, 1.0 - 1e-6))
    out = np.empty(int(length), dtype=np.float64)
    for step in range(int(burn_in) + int(length)):
        x = float(np.cos(int(order) * np.arccos(np.clip(x, -1.0, 1.0))))
        x = float(np.clip(x, -1.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = 0.5 * (x + 1.0)
    return out.astype(np.float32, copy=False)


_CHAOS_CACHE: dict[tuple[str, str, int, int, int], np.ndarray] = {}


def chaos_sequence(user_id: str, ctm_seed: str, dim: int, *, order: int, burn_in: int) -> np.ndarray:
    key = (str(user_id), str(ctm_seed), int(dim), int(order), int(burn_in))
    if key not in _CHAOS_CACHE:
        params = {"order": int(order), "burn_in": int(burn_in)}
        seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", params)
        _CHAOS_CACHE[key] = chebyshev_sequence(seed, int(dim), order=int(order), burn_in=int(burn_in))
    return _CHAOS_CACHE[key]


def average_rank_desc(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and abs(float(sorted_arr[end]) - float(sorted_arr[start])) <= 1e-12:
            end += 1
        ranks[order[start:end]] = 0.5 * float(start + end - 1)
        start = end
    return ranks


def rank_desc_current(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


def select_confidence_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    G: int,
    reliability: np.ndarray,
    *,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=int(order), burn_in=int(burn_in))
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(G)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(G)].astype(np.int64, copy=False)


def sanitize_confidence(confidence: np.ndarray, confidence_power: float = 2.0) -> np.ndarray:
    conf = np.abs(np.asarray(confidence, dtype=np.float32))
    conf = np.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.clip(conf, a_min=EPS, a_max=None)
    conf = conf / (np.mean(conf, axis=1, keepdims=True) + EPS)
    conf = np.clip(conf, a_min=EPS, a_max=None)
    return np.power(conf, float(confidence_power)).astype(np.float32, copy=False)


def prepare_d4_source(
    split_data: LoadedEmbeddingSplit,
    hard_bits: np.ndarray,
    confidence_values: np.ndarray,
    *,
    confidence_power: float = 2.0,
) -> PreparedD4Source:
    if split_data.user_ids is None:
        raise ValueError("split_data.user_ids is required for D4 evaluation")
    order_ids = split_data.order_ids if split_data.order_ids is not None else np.arange(split_data.num_samples, dtype=np.int64)
    paths = split_data.paths if split_data.paths is not None else np.asarray(["" for _ in range(split_data.num_samples)], dtype=object)
    order = sorted(range(split_data.num_samples), key=lambda idx: (str(split_data.user_ids[idx]), int(order_ids[idx]), str(paths[idx]), int(idx)))
    bits_sorted = np.asarray(hard_bits, dtype=np.uint8)[order]
    conf_sorted = sanitize_confidence(np.asarray(confidence_values, dtype=np.float32)[order], confidence_power=confidence_power)
    user_sorted = np.asarray(split_data.user_ids, dtype=object)[order]
    order_sorted = np.asarray(order_ids, dtype=np.int64)[order]
    grouped: dict[str, list[int]] = {}
    for idx, user_id in enumerate(user_sorted.tolist()):
        grouped.setdefault(str(user_id), []).append(idx)
    grouped = {user_id: sorted(indices, key=lambda item: int(order_sorted[item])) for user_id, indices in sorted(grouped.items()) if len(indices) >= 2}
    all_probe_by_user = {user_id: np.asarray(indices[1:], dtype=np.int64) for user_id, indices in grouped.items()}
    attack_probe_indices: dict[str, np.ndarray] = {}
    for target_user in grouped:
        chunks = [probe_indices for user_id, probe_indices in all_probe_by_user.items() if user_id != target_user]
        attack_probe_indices[target_user] = np.concatenate(chunks).astype(np.int64, copy=False) if chunks else np.asarray([], dtype=np.int64)
    return PreparedD4Source(
        binary=bits_sorted,
        powered_confidence=conf_sorted,
        grouped=grouped,
        attack_probe_indices=attack_probe_indices,
        users=sorted(grouped.keys()),
        dim=int(bits_sorted.shape[1]),
        sorted_user_ids=user_sorted,
        sorted_paths=np.asarray(paths, dtype=object)[order],
    )


def build_selected_index_pack(
    users: list[str],
    reliability: np.ndarray,
    *,
    seed_prefix: str = "stability",
    num_seeds: int = 100,
    dim: int = 1024,
    G: int = 768,
    eta: float = 0.04,
    order: int = 6,
    burn_in: int = 100,
) -> SelectedIndexPack:
    correct: dict[int, dict[str, np.ndarray]] = {}
    revocation: dict[int, dict[str, np.ndarray]] = {}
    unknown: dict[int, dict[str, np.ndarray]] = {}
    rel = np.asarray(reliability, dtype=np.float32)
    for seed_index in range(int(num_seeds)):
        base_key = ctm_master_key(int(seed_index), str(seed_prefix), unknown=False)
        unknown_key = ctm_master_key(int(seed_index), str(seed_prefix), unknown=True)
        correct[int(seed_index)] = {}
        revocation[int(seed_index)] = {}
        unknown[int(seed_index)] = {}
        for user_id in users:
            correct[int(seed_index)][user_id] = select_confidence_chaos_bits(
                user_id,
                f"{base_key}::{VERSION_ID}",
                int(dim),
                int(G),
                rel,
                eta=float(eta),
                order=int(order),
                burn_in=int(burn_in),
            )
            revocation[int(seed_index)][user_id] = select_confidence_chaos_bits(
                user_id,
                f"{base_key}::{REVOCATION_VERSION_ID}",
                int(dim),
                int(G),
                rel,
                eta=float(eta),
                order=int(order),
                burn_in=int(burn_in),
            )
            unknown[int(seed_index)][user_id] = select_confidence_chaos_bits(
                user_id,
                f"{unknown_key}::{VERSION_ID}::unknown",
                int(dim),
                int(G),
                rel,
                eta=float(eta),
                order=int(order),
                burn_in=int(burn_in),
            )
    return SelectedIndexPack(correct=correct, revocation=revocation, unknown=unknown)


def weighted_distances(
    enroll_bits: np.ndarray,
    enroll_confidence: np.ndarray,
    probe_bits: np.ndarray,
    probe_confidence: np.ndarray,
) -> np.ndarray:
    if probe_bits.size == 0:
        return np.asarray([], dtype=np.float32)
    mismatch = (probe_bits != enroll_bits[None, :]).astype(np.float32, copy=False)
    weights = np.minimum(probe_confidence, enroll_confidence[None, :]).astype(np.float32, copy=False)
    return (np.sum(mismatch * weights, axis=1) / (np.sum(weights, axis=1) + EPS)).astype(np.float32, copy=False)


def compute_distance_eer(positive_distances: np.ndarray, negative_distances: np.ndarray) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float64)
    negative = np.asarray(negative_distances, dtype=np.float64)
    if positive.size == 0 or negative.size == 0:
        return {"eer": math.nan, "eer_threshold": math.nan}
    thresholds = np.unique(np.concatenate([positive, negative]))
    best_gap = math.inf
    best_eer = math.nan
    best_threshold = math.nan
    for threshold in thresholds.tolist():
        far = float(np.mean(negative <= threshold))
        frr = float(np.mean(positive > threshold))
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_eer = 0.5 * (far + frr)
            best_threshold = float(threshold)
    return {"eer": best_eer, "eer_threshold": best_threshold}


def quantile_summary(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "p001": math.nan,
            "p005": math.nan,
            "p01": math.nan,
            "p05": math.nan,
            "p10": math.nan,
            "p25": math.nan,
            "p50": math.nan,
            "p75": math.nan,
            "p90": math.nan,
            "p95": math.nan,
            "p99": math.nan,
            "p995": math.nan,
            "p999": math.nan,
            "max": math.nan,
        }
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p001": float(np.quantile(arr, 0.001)),
        "p005": float(np.quantile(arr, 0.005)),
        "p01": float(np.quantile(arr, 0.01)),
        "p05": float(np.quantile(arr, 0.05)),
        "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "p995": float(np.quantile(arr, 0.995)),
        "p999": float(np.quantile(arr, 0.999)),
        "max": float(np.max(arr)),
    }


@contextlib.contextmanager
def temp_sys_path(path: str | Path) -> Iterator[None]:
    text = str(path)
    sys.path.insert(0, text)
    try:
        yield
    finally:
        if text in sys.path:
            sys.path.remove(text)


def load_module_from_path(module_name: str, path: str | Path, *, extra_sys_path: str | Path | None = None) -> Any:
    file_path = Path(path)
    hidden_modules: dict[str, Any] = {}
    if extra_sys_path is not None:
        shadow_dir = Path(extra_sys_path)
        for candidate_name in [
            "metric_utils",
            "d4_eval_adapter",
            "embedding_loader",
            "reliability_utils",
            "pair_sampler",
            "hard_negative_sampler",
            "binary_head_losses",
            "binary_head_models",
            "refine_losses",
            "refine_models",
        ]:
            candidate_path = shadow_dir / f"{candidate_name}.py"
            if candidate_path.exists() and candidate_name in sys.modules:
                current_module = sys.modules[candidate_name]
                current_path = getattr(current_module, "__file__", "")
                if current_path and Path(current_path).resolve() != candidate_path.resolve():
                    hidden_modules[candidate_name] = sys.modules.pop(candidate_name)
    if extra_sys_path is None:
        context = contextlib.nullcontext()
    else:
        context = temp_sys_path(extra_sys_path)
    try:
        with context:
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"unable to load module from {file_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module
    finally:
        for candidate_name, candidate_module in hidden_modules.items():
            sys.modules[candidate_name] = candidate_module


def run_model_inference_local(
    model: torch.nn.Module,
    embeddings: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    q_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(embeddings.shape[0]), int(batch_size)):
            end = min(int(embeddings.shape[0]), start + int(batch_size))
            batch = torch.from_numpy(np.asarray(embeddings[start:end], dtype=np.float32)).to(device)
            outputs = model(batch)
            q_chunks.append(outputs.q.detach().cpu().numpy().astype(np.float32, copy=False))
    q_values = np.concatenate(q_chunks, axis=0).astype(np.float32, copy=False)
    hard_bits = (q_values >= 0.0).astype(np.uint8, copy=False)
    return q_values, hard_bits


def format_float(value: float) -> str:
    if not is_finite(value):
        return "NaN"
    return f"{float(value):.12g}"
