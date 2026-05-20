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
from .pair_builder import PairTable


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"


def stable_hash_to_float_seed(*items: Any) -> float:
    payload = "||".join(json.dumps(item, sort_keys=True, separators=(",", ":"), default=str) for item in items)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return float(np.clip((value + 0.5) / float(1 << 128), 1e-6, 1.0 - 1e-6))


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
    if hi - lo < 1e-6:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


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


def build_reliability_from_profile(profile_cache: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    with Path(profile_cache).open("rb") as handle:
        payload = pickle.load(handle)
    rows = list(payload["profile_rows"])
    conf = np.asarray([float(row["train_confidence_mean"]) for row in rows], dtype=np.float64)
    stability = np.asarray([float(row["train_genuine_stability"]) for row in rows], dtype=np.float64)
    formula = 0.3 * rank_percentile(conf) + 0.7 * rank_percentile(stability)
    selector_reliability = rank_percentile(formula).astype(np.float32)
    return selector_reliability, {"source": str(profile_cache), "num_profile_rows": int(len(rows))}


def _select_bits(user_id: str, ctm_seed: str, dim: int, g_count: int, reliability: np.ndarray, eta: float, order: int, burn_in: int) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    params = {"order": int(order), "burn_in": int(burn_in)}
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", params)
    chaos = chebyshev_sequence(seed, int(dim), order=order, burn_in=burn_in)
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)


def selected_indices_by_local_id(local_ids: np.ndarray, config: dict[str, Any], dim: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    final_cfg = json.loads(Path(config["final_d4_config"]).read_text(encoding="utf-8")).get("final_d4")
    if final_cfg is None:
        final_cfg = json.loads(Path(config["final_d4_config"]).read_text(encoding="utf-8")).get("selector", {})
    g_count = int(final_cfg.get("G", 768))
    eta = float(final_cfg.get("eta", 0.04))
    order = int(final_cfg.get("order", 6))
    burn_in = int(final_cfg.get("burn_in", 100))
    seed_prefix = str(config.get("d4_seed_prefix") or final_cfg.get("seed_prefix", "stability"))
    seed_index = int(config.get("selected_seed_index", 0))
    ctm_seed = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{seed_index:03d}::{VERSION_ID}"
    reliability, info = build_reliability_from_profile(config["profile_cache"])
    out: dict[str, np.ndarray] = {}
    for user in sorted(set(local_ids.astype(str))):
        out[user] = _select_bits(user, ctm_seed, int(dim), int(g_count), reliability, eta, order, burn_in)
    info.update({"G": g_count, "eta": eta, "order": order, "burn_in": burn_in, "seed_prefix": seed_prefix, "seed_index": seed_index, "ctm_seed": ctm_seed})
    return out, info


def build_score_configs(config: dict[str, Any], selected_available: bool) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for source in config["sources"]:
        source_id = source["source_id"]
        if selected_available:
            configs.append(
                {
                    "source_id": source_id,
                    "checkpoint": source.get("checkpoint", ""),
                    "method": "hard_hamming_selected",
                    "candidate_for_selection": False,
                    "w_max": "",
                    "selected_dims_used": True,
                    "selected_resource_mode": "profile_cache_seed0",
                }
            )
            for w_max in config["w_max_grid"]:
                configs.append(
                    {
                        "source_id": source_id,
                        "checkpoint": source.get("checkpoint", ""),
                        "method": "confidence_weighted_hamming",
                        "candidate_for_selection": True,
                        "w_max": float(w_max),
                        "selected_dims_used": True,
                        "selected_resource_mode": "profile_cache_seed0",
                    }
                )
        for w_max in config["w_max_grid"]:
            configs.append(
                {
                    "source_id": source_id,
                    "checkpoint": source.get("checkpoint", ""),
                    "method": "confidence_weighted_hamming",
                    "candidate_for_selection": not bool(selected_available),
                    "w_max": float(w_max),
                    "selected_dims_used": False,
                    "selected_resource_mode": "full1024",
                }
            )
    return configs


def score_slug(spec: dict[str, Any]) -> str:
    method = str(spec["method"])
    selected = "selected_finald4" if spec.get("selected_dims_used") else "full1024"
    w = spec.get("w_max", "")
    w_txt = "none" if w == "" else str(w).replace(".", "p")
    return f"{spec['source_id']}__{method}__w{w_txt}__{selected}"


def _split_source(source: LoadedSource, split: str):
    return source.test if split.startswith("final") else source.train


def compute_scores_for_pairs(
    source: LoadedSource,
    pairs: PairTable,
    spec: dict[str, Any],
    config: dict[str, Any],
    selected_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, Any]]] | None = None,
    batch_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    split_payload = _split_source(source, pairs.split)
    if split_payload.z is None:
        raise ValueError(f"source {source.source_id} has no z field")
    z = split_payload.z.astype(np.float32, copy=False)
    bits = z >= 0.0
    local_ids = split_payload.local_finger_ids.astype(str)
    selected = bool(spec.get("selected_dims_used"))
    selected_by_user: dict[str, np.ndarray] | None = None
    selected_info: dict[str, Any] = {}
    if selected:
        if selected_cache is None:
            selected_cache = {}
        key = (source.source_id, "test" if pairs.split.startswith("final") else "train")
        if key not in selected_cache:
            selected_cache[key] = selected_indices_by_local_id(local_ids, config, int(z.shape[1]))
        selected_by_user, selected_info = selected_cache[key]
    distances = np.empty(len(pairs.label), dtype=np.float32)
    sum_weight_mean = np.zeros(len(pairs.label), dtype=np.float32)
    zero_weight = np.zeros(len(pairs.label), dtype=bool)
    method = str(spec["method"])
    eps = float(config.get("eps", 1e-8))
    for start in range(0, len(pairs.label), batch_size):
        end = min(start + batch_size, len(pairs.label))
        left = pairs.left_index[start:end]
        right = pairs.right_index[start:end]
        if selected and selected_by_user is not None:
            batch_dist = np.empty(end - start, dtype=np.float32)
            batch_weight = np.zeros(end - start, dtype=np.float32)
            batch_zero = np.zeros(end - start, dtype=bool)
            groups: dict[str, list[int]] = defaultdict(list)
            for pos, idx in enumerate(left):
                groups[str(local_ids[int(idx)])].append(pos)
            for user, positions_list in groups.items():
                positions = np.asarray(positions_list, dtype=np.int64)
                sel = selected_by_user[user]
                lidx = left[positions]
                ridx = right[positions]
                if method == "hard_hamming_selected":
                    batch_dist[positions] = np.mean(bits[lidx][:, sel] != bits[ridx][:, sel], axis=1, dtype=np.float32)
                    batch_weight[positions] = 0.0
                else:
                    weights = np.minimum(np.abs(z[lidx][:, sel]), np.abs(z[ridx][:, sel]))
                    weights = np.clip(weights, 0.0, float(spec["w_max"]))
                    mismatch = bits[lidx][:, sel] != bits[ridx][:, sel]
                    sums = np.sum(weights, axis=1)
                    batch_dist[positions] = (np.sum(weights * mismatch, axis=1) / np.maximum(sums, eps)).astype(np.float32)
                    batch_weight[positions] = (sums / float(sel.size)).astype(np.float32)
                    batch_zero[positions] = sums <= eps
            distances[start:end] = batch_dist
            sum_weight_mean[start:end] = batch_weight
            zero_weight[start:end] = batch_zero
        else:
            if method == "hard_hamming_selected":
                distances[start:end] = np.mean(bits[left] != bits[right], axis=1, dtype=np.float32)
            else:
                weights = np.minimum(np.abs(z[left]), np.abs(z[right]))
                weights = np.clip(weights, 0.0, float(spec["w_max"]))
                mismatch = bits[left] != bits[right]
                sums = np.sum(weights, axis=1)
                distances[start:end] = (np.sum(weights * mismatch, axis=1) / np.maximum(sums, eps)).astype(np.float32)
                sum_weight_mean[start:end] = (sums / float(z.shape[1])).astype(np.float32)
                zero_weight[start:end] = sums <= eps
    effective_dim = int(selected_info.get("G", z.shape[1])) if selected else int(z.shape[1])
    meta = {
        "effective_dim": effective_dim,
        "selected_info": selected_info,
        "sum_weight_mean": float(np.mean(sum_weight_mean)) if len(sum_weight_mean) else 0.0,
        "zero_weight_pairs": int(np.sum(zero_weight)),
    }
    return distances, sum_weight_mean, meta


def write_score_csv(path: Path, pairs: PairTable, source_id: str, spec: dict[str, Any], distances: np.ndarray, sum_weight_mean: np.ndarray, effective_dim: int) -> None:
    fields = [
        "pair_id",
        "label",
        "distance",
        "source_id",
        "method",
        "w_max",
        "selected_dims_used",
        "effective_dim",
        "sum_weight_mean",
        "zero_weight_pair",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(len(pairs.label)):
            zero = bool(sum_weight_mean[i] <= 1e-12 and spec["method"] == "confidence_weighted_hamming")
            writer.writerow(
                {
                    "pair_id": str(pairs.pair_id[i]),
                    "label": int(pairs.label[i]),
                    "distance": float(distances[i]),
                    "source_id": source_id,
                    "method": spec["method"],
                    "w_max": spec.get("w_max", ""),
                    "selected_dims_used": bool(spec.get("selected_dims_used")),
                    "effective_dim": int(effective_dim),
                    "sum_weight_mean": float(sum_weight_mean[i]),
                    "zero_weight_pair": zero,
                }
            )


def score_configs(
    config: dict[str, Any],
    sources: dict[str, LoadedSource],
    pair_tables: dict[str, PairTable],
    specs: list[dict[str, Any]],
    splits: list[str],
    append_inventory: bool = False,
) -> list[dict[str, Any]]:
    root = Path(config["experiment_root"])
    inventory_path = root / "results" / "distance_score_inventory.csv"
    fields = [
        "split",
        "source_id",
        "method",
        "w_max",
        "selected_dims_used",
        "selected_resource_mode",
        "effective_dim",
        "num_pairs",
        "num_genuine",
        "num_impostor",
        "score_csv",
        "sum_weight_mean",
        "zero_weight_pairs",
        "candidate_for_selection",
    ]
    rows: list[dict[str, Any]] = []
    selected_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    for split in splits:
        pairs = pair_tables[split]
        for spec in specs:
            source_id = spec["source_id"]
            if source_id not in sources:
                continue
            slug = score_slug(spec)
            path = root / "cache" / f"scores_{split}_{slug}.csv"
            distances, sum_weights, meta = compute_scores_for_pairs(sources[source_id], pairs, spec, config, selected_cache)
            write_score_csv(path, pairs, source_id, spec, distances, sum_weights, int(meta["effective_dim"]))
            row = {
                "split": split,
                "source_id": source_id,
                "method": spec["method"],
                "w_max": spec.get("w_max", ""),
                "selected_dims_used": bool(spec.get("selected_dims_used")),
                "selected_resource_mode": spec.get("selected_resource_mode", ""),
                "effective_dim": int(meta["effective_dim"]),
                "num_pairs": int(len(pairs.label)),
                "num_genuine": int(np.sum(pairs.label == 1)),
                "num_impostor": int(np.sum(pairs.label == 0)),
                "score_csv": str(path),
                "sum_weight_mean": float(meta["sum_weight_mean"]),
                "zero_weight_pairs": int(meta["zero_weight_pairs"]),
                "candidate_for_selection": bool(spec.get("candidate_for_selection")),
            }
            rows.append(row)
    mode = "a" if append_inventory and inventory_path.exists() else "w"
    with inventory_path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if mode == "w":
            writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return rows


def load_score_file(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels: list[int] = []
    distances: list[float] = []
    pair_ids: list[str] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pair_ids.append(row["pair_id"])
            labels.append(int(row["label"]))
            distances.append(float(row["distance"]))
    return np.asarray(distances, dtype=np.float32), np.asarray(labels, dtype=np.int8), pair_ids
