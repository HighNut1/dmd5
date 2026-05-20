from __future__ import annotations

import csv
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .embedding_loader import LoadedSource


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"


def stable_hash_to_float_seed(*items: Any) -> float:
    payload = "||".join(json.dumps(item, sort_keys=True, separators=(",", ":"), default=str) for item in items)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return float(np.clip((value + 0.5) / float(1 << 128), 1e-6, 1.0 - 1e-6))


def chebyshev_sequence(seed: float, length: int, order: int, burn_in: int) -> np.ndarray:
    x = 2.0 * float(np.clip(seed, 1e-6, 1.0 - 1e-6)) - 1.0
    out = np.empty(int(length), dtype=np.float64)
    for step in range(int(burn_in) + int(length)):
        x = float(np.cos(int(order) * np.arccos(np.clip(x, -1.0, 1.0))))
        if step >= int(burn_in):
            out[step - int(burn_in)] = 0.5 * (x + 1.0)
    return out.astype(np.float32, copy=False)


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[order] = np.arange(arr.size, dtype=np.float64)
    return ranks / float(arr.size - 1)


def normalize_score(values: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _average_rank_desc(values: np.ndarray) -> np.ndarray:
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


def _rank_desc_current(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def build_reliability_from_profile(profile_cache: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    with Path(profile_cache).open("rb") as handle:
        payload = pickle.load(handle)
    rows = list(payload["profile_rows"])
    conf = np.asarray([float(row["train_confidence_mean"]) for row in rows], dtype=np.float64)
    stability = np.asarray([float(row["train_genuine_stability"]) for row in rows], dtype=np.float64)
    formula = 0.3 * rank_percentile(conf) + 0.7 * rank_percentile(stability)
    return rank_percentile(formula).astype(np.float32), {"source": str(profile_cache), "num_profile_rows": len(rows)}


def _select_bits(user_id: str, ctm_seed: str, dim: int, g_count: int, reliability: np.ndarray, eta: float, order: int, burn_in: int) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", {"order": int(order), "burn_in": int(burn_in)})
    chaos = chebyshev_sequence(seed, int(dim), order=order, burn_in=burn_in)
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(g_count)].astype(np.int64)
    rank_reliability = _average_rank_desc(rel)
    rank_chaos = _rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(g_count)].astype(np.int64)


def selected_indices_by_local_id(local_ids: np.ndarray, config: dict[str, Any], dim: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    final_cfg = json.loads(Path(config["final_d4_config"]).read_text(encoding="utf-8"))
    selector = final_cfg.get("selector", final_cfg.get("final_d4", {}))
    g_count = int(selector.get("G", 768))
    eta = float(selector.get("eta", 0.04))
    order = int(selector.get("order", 6))
    burn_in = int(selector.get("burn_in", 100))
    seed_prefix = str(config.get("d4_seed_prefix") or selector.get("seed_prefix", "stability"))
    seed_index = int(config.get("selected_seed_index", 0))
    ctm_seed = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{seed_index:03d}::{VERSION_ID}"
    reliability, info = build_reliability_from_profile(config["profile_cache"])
    out: dict[str, np.ndarray] = {}
    for user in sorted(set(local_ids.astype(str))):
        out[user] = _select_bits(user, ctm_seed, int(dim), int(g_count), reliability, eta, order, burn_in)
    info.update({"G": g_count, "eta": eta, "order": order, "burn_in": burn_in, "seed_prefix": seed_prefix, "seed_index": seed_index, "ctm_seed": ctm_seed})
    return out, info


def load_weight_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_scores_for_pairs(
    source: LoadedSource,
    pairs: Any,
    weights: np.ndarray,
    config: dict[str, Any],
    selected_dims_used: bool = True,
    selected_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, Any]]] | None = None,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    split_payload = source.test if str(pairs.split).startswith("final") else source.train
    bits = split_payload.hard_binary
    if bits is None:
        if split_payload.z is None:
            raise ValueError(f"{source.source_id} has no hard binary or z")
        bits = np.where(split_payload.z >= 0, 1, -1).astype(np.int8)
    local_ids = split_payload.local_finger_ids.astype(str)
    w_full = np.asarray(weights, dtype=np.float32)
    eps = float(config.get("eps", 1e-8))
    batch = int(batch_size or config.get("score_batch_size", 8192))
    distances = np.empty(len(pairs.label), dtype=np.float32)
    sum_weight = np.empty(len(pairs.label), dtype=np.float32)
    selected_info: dict[str, Any] = {}
    selected_by_user: dict[str, np.ndarray] | None = None
    if selected_dims_used:
        if selected_cache is None:
            selected_cache = {}
        cache_key = (source.source_id, "test" if str(pairs.split).startswith("final") else "train")
        if cache_key not in selected_cache:
            selected_cache[cache_key] = selected_indices_by_local_id(local_ids, config, int(bits.shape[1]))
        selected_by_user, selected_info = selected_cache[cache_key]
    for start in range(0, len(pairs.label), batch):
        end = min(start + batch, len(pairs.label))
        left = pairs.left_index[start:end]
        right = pairs.right_index[start:end]
        if selected_dims_used and selected_by_user is not None:
            groups: dict[str, list[int]] = defaultdict(list)
            for pos, idx in enumerate(left):
                groups[str(local_ids[int(idx)])].append(pos)
            for user, pos_list in groups.items():
                pos = np.asarray(pos_list, dtype=np.int64)
                sel = selected_by_user[user]
                w = w_full[sel]
                denom = float(np.sum(w))
                mismatch = bits[left[pos]][:, sel] != bits[right[pos]][:, sel]
                distances[start + pos] = (mismatch.astype(np.float32) @ w) / max(denom, eps)
                sum_weight[start + pos] = denom
        else:
            w = w_full[: bits.shape[1]]
            denom = float(np.sum(w))
            mismatch = bits[left] != bits[right]
            distances[start:end] = (mismatch.astype(np.float32) @ w) / max(denom, eps)
            sum_weight[start:end] = denom
    effective_dim = int(selected_info.get("G", bits.shape[1])) if selected_dims_used else int(np.count_nonzero(w_full))
    meta = {
        "effective_dim": effective_dim,
        "sum_weight_mean": float(np.mean(sum_weight)) if sum_weight.size else 0.0,
        "sum_weight_min": float(np.min(sum_weight)) if sum_weight.size else 0.0,
        "zero_weight_pairs": int(np.sum(sum_weight <= eps)),
    }
    return distances, sum_weight, meta


def compute_scores_matrix(
    source: LoadedSource,
    pairs: Any,
    weight_rows: list[dict[str, Any]],
    config: dict[str, Any],
    selected_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, Any]]] | None = None,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if not weight_rows:
        return np.empty((len(pairs.label), 0), dtype=np.float32), np.empty((0,), dtype=np.float32)
    weights = np.asarray([row["weights"] for row in weight_rows], dtype=np.float32)
    selected_dims_used = bool(weight_rows[0].get("selected_dims_used", True))
    split_payload = source.test if str(pairs.split).startswith("final") else source.train
    bits = split_payload.hard_binary
    if bits is None:
        if split_payload.z is None:
            raise ValueError(f"{source.source_id} has no hard binary or z")
        bits = np.where(split_payload.z >= 0, 1, -1).astype(np.int8)
    local_ids = split_payload.local_finger_ids.astype(str)
    eps = float(config.get("eps", 1e-8))
    batch = int(batch_size or config.get("matrix_score_batch_size", 4096))
    out = np.empty((len(pairs.label), weights.shape[0]), dtype=np.float32)
    denom_acc = np.zeros(weights.shape[0], dtype=np.float64)
    denom_n = 0
    if selected_dims_used:
        if selected_cache is None:
            selected_cache = {}
        cache_key = (source.source_id, "test" if str(pairs.split).startswith("final") else "train")
        if cache_key not in selected_cache:
            selected_cache[cache_key] = selected_indices_by_local_id(local_ids, config, int(bits.shape[1]))
        selected_by_user = selected_cache[cache_key][0]
    else:
        selected_by_user = None
    for start in range(0, len(pairs.label), batch):
        end = min(start + batch, len(pairs.label))
        left = pairs.left_index[start:end]
        right = pairs.right_index[start:end]
        if selected_dims_used and selected_by_user is not None:
            groups: dict[str, list[int]] = defaultdict(list)
            for pos, idx in enumerate(left):
                groups[str(local_ids[int(idx)])].append(pos)
            for user, pos_list in groups.items():
                pos = np.asarray(pos_list, dtype=np.int64)
                sel = selected_by_user[user]
                w_sel = weights[:, sel]
                denom = np.maximum(np.sum(w_sel, axis=1), eps).astype(np.float32)
                mismatch = (bits[left[pos]][:, sel] != bits[right[pos]][:, sel]).astype(np.float32)
                out[start + pos, :] = (mismatch @ w_sel.T) / denom[None, :]
                denom_acc += denom.astype(np.float64) * len(pos)
                denom_n += len(pos)
        else:
            w = weights[:, : bits.shape[1]]
            denom = np.maximum(np.sum(w, axis=1), eps).astype(np.float32)
            mismatch = (bits[left] != bits[right]).astype(np.float32)
            out[start:end, :] = (mismatch @ w.T) / denom[None, :]
            denom_acc += denom.astype(np.float64) * (end - start)
            denom_n += end - start
    return out, (denom_acc / max(1, denom_n)).astype(np.float32)


def write_score_csv(
    path: Path,
    pairs: Any,
    distances: np.ndarray,
    sum_weight: np.ndarray,
    source_id: str,
    weight_config_id: str,
    effective_dim: int,
) -> None:
    fields = ["pair_id", "label", "distance", "source_id", "weight_config_id", "effective_dim", "sum_weight", "split"]
    path.parent.mkdir(parents=True, exist_ok=True)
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
                    "weight_config_id": weight_config_id,
                    "effective_dim": int(effective_dim),
                    "sum_weight": float(sum_weight[i]),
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

