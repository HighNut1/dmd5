from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .embedding_loader import LoadedSource
from .ternary_code import make_ternary_code, selected_indices_by_local_id


def _split_payload(source: LoadedSource, split: str):
    return source.test if str(split).startswith("final") else source.train


def _dim_size(dim_mode: str) -> int:
    return 768 if dim_mode == "selected_finald4" else 1024


def apply_min_effective_bits(base_distance: np.ndarray, effective_bits: np.ndarray, min_effective_bits: int) -> tuple[np.ndarray, np.ndarray]:
    invalid = np.asarray(effective_bits) < int(min_effective_bits)
    distances = np.asarray(base_distance, dtype=np.float32).copy()
    distances[invalid] = 1.0
    return distances, invalid


def compute_ternary_base_from_code(
    source: LoadedSource,
    pairs: Any,
    code: np.ndarray,
    dim_mode: str,
    config: dict[str, Any],
    selected_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, Any]]] | None = None,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    split_payload = _split_payload(source, pairs.split)
    local_ids = split_payload.local_finger_ids.astype(str)
    selected = dim_mode == "selected_finald4"
    selected_by_user: dict[str, np.ndarray] | None = None
    selected_info: dict[str, Any] = {}
    if selected:
        if selected_cache is None:
            selected_cache = {}
        cache_key = (source.source_id, "test" if str(pairs.split).startswith("final") else "train")
        if cache_key not in selected_cache:
            selected_cache[cache_key] = selected_indices_by_local_id(local_ids, config, int(code.shape[1]))
        selected_by_user, selected_info = selected_cache[cache_key]
    batch = int(batch_size or config.get("score_batch_size", 8192))
    base = np.empty(len(pairs.label), dtype=np.float32)
    effective = np.empty(len(pairs.label), dtype=np.int32)
    for start in range(0, len(pairs.label), batch):
        end = min(start + batch, len(pairs.label))
        left = pairs.left_index[start:end]
        right = pairs.right_index[start:end]
        if selected and selected_by_user is not None:
            groups: dict[str, list[int]] = defaultdict(list)
            for pos, idx in enumerate(left):
                groups[str(local_ids[int(idx)])].append(pos)
            for user, pos_list in groups.items():
                pos = np.asarray(pos_list, dtype=np.int64)
                sel = selected_by_user[user]
                cl = code[left[pos]][:, sel]
                cr = code[right[pos]][:, sel]
                valid = (cl != 0) & (cr != 0)
                eff = np.sum(valid, axis=1).astype(np.int32)
                mismatch = np.sum(valid & (cl != cr), axis=1).astype(np.float32)
                base[start + pos] = mismatch / np.maximum(eff, 1)
                effective[start + pos] = eff
        else:
            cl = code[left]
            cr = code[right]
            valid = (cl != 0) & (cr != 0)
            eff = np.sum(valid, axis=1).astype(np.int32)
            mismatch = np.sum(valid & (cl != cr), axis=1).astype(np.float32)
            base[start:end] = mismatch / np.maximum(eff, 1)
            effective[start:end] = eff
    dim = int(selected_info.get("G", _dim_size(dim_mode))) if selected else int(code.shape[1])
    meta = {
        "dim_mode": dim_mode,
        "dim_size": dim,
        "effective_bits_mean": float(np.mean(effective)) if effective.size else 0.0,
        "effective_bits_p5": float(np.percentile(effective, 5)) if effective.size else 0.0,
        "effective_bits_min": int(np.min(effective)) if effective.size else 0,
        "selected_info": selected_info,
    }
    return base, effective, meta


def compute_ternary_scores(
    source: LoadedSource,
    pairs: Any,
    tau: float,
    min_effective_bits: int,
    dim_mode: str,
    config: dict[str, Any],
    selected_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, Any]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    split_payload = _split_payload(source, pairs.split)
    if split_payload.z is None:
        raise ValueError(f"{source.source_id} has no z/prebinary field for ternary CTM")
    code = make_ternary_code(split_payload.z, float(tau))
    base, effective, meta = compute_ternary_base_from_code(source, pairs, code, dim_mode, config, selected_cache)
    distances, invalid = apply_min_effective_bits(base, effective, int(min_effective_bits))
    meta.update(
        {
            "tau": float(tau),
            "min_effective_bits": int(min_effective_bits),
            "invalid_pair_ratio": float(np.mean(invalid)) if invalid.size else 0.0,
            "zero_ratio": float(1.0 - np.mean(effective / max(1, int(meta["dim_size"])))) if effective.size else 0.0,
        }
    )
    return distances, effective, invalid, meta


def compute_hard_hamming_scores(
    source: LoadedSource,
    pairs: Any,
    dim_mode: str,
    config: dict[str, Any],
    selected_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, Any]]] | None = None,
    batch_size: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    split_payload = _split_payload(source, pairs.split)
    bits = split_payload.hard_binary
    if bits is None:
        if split_payload.z is None:
            raise ValueError(f"{source.source_id} has no hard_binary or z")
        bits = np.where(split_payload.z >= 0, 1, -1).astype(np.int8)
    local_ids = split_payload.local_finger_ids.astype(str)
    selected = dim_mode == "selected_finald4"
    selected_by_user: dict[str, np.ndarray] | None = None
    selected_info: dict[str, Any] = {}
    if selected:
        if selected_cache is None:
            selected_cache = {}
        cache_key = (source.source_id, "test" if str(pairs.split).startswith("final") else "train")
        if cache_key not in selected_cache:
            selected_cache[cache_key] = selected_indices_by_local_id(local_ids, config, int(bits.shape[1]))
        selected_by_user, selected_info = selected_cache[cache_key]
    batch = int(batch_size or config.get("score_batch_size", 8192))
    distances = np.empty(len(pairs.label), dtype=np.float32)
    for start in range(0, len(pairs.label), batch):
        end = min(start + batch, len(pairs.label))
        left = pairs.left_index[start:end]
        right = pairs.right_index[start:end]
        if selected and selected_by_user is not None:
            groups: dict[str, list[int]] = defaultdict(list)
            for pos, idx in enumerate(left):
                groups[str(local_ids[int(idx)])].append(pos)
            for user, pos_list in groups.items():
                pos = np.asarray(pos_list, dtype=np.int64)
                sel = selected_by_user[user]
                distances[start + pos] = np.mean(bits[left[pos]][:, sel] != bits[right[pos]][:, sel], axis=1, dtype=np.float32)
        else:
            distances[start:end] = np.mean(bits[left] != bits[right], axis=1, dtype=np.float32)
    return distances, {"dim_mode": dim_mode, "dim_size": int(selected_info.get("G", bits.shape[1])) if selected else int(bits.shape[1])}


def write_score_csv(
    path: Path,
    pairs: Any,
    distances: np.ndarray,
    source_id: str,
    tau: float | str,
    min_effective_bits: int | str,
    dim_mode: str,
    effective_bits: np.ndarray | None = None,
    invalid_pair: np.ndarray | None = None,
) -> None:
    fields = ["pair_id", "label", "distance", "source_id", "tau", "min_effective_bits", "dim_mode", "effective_bits", "invalid_pair", "split"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if effective_bits is None:
        effective_bits = np.full(len(pairs.label), "", dtype=object)
    if invalid_pair is None:
        invalid_pair = np.full(len(pairs.label), False, dtype=bool)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(len(pairs.label)):
            writer.writerow(
                {
                    "pair_id": str(pairs.pair_id[i]),
                    "label": int(pairs.label[i]),
                    "distance": float(distances[i]),
                    "source_id": source_id,
                    "tau": tau,
                    "min_effective_bits": min_effective_bits,
                    "dim_mode": dim_mode,
                    "effective_bits": effective_bits[i],
                    "invalid_pair": bool(invalid_pair[i]),
                    "split": pairs.split,
                }
            )


def load_score_file(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    distances: list[float] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pair_ids.append(row["pair_id"])
            labels.append(int(row["label"]))
            distances.append(float(row["distance"]))
    return np.asarray(distances, dtype=np.float32), np.asarray(labels, dtype=np.int8), pair_ids

