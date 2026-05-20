from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"


def make_ternary_code(z: np.ndarray, tau: float) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float32)
    code = np.zeros(arr.shape, dtype=np.int8)
    code[arr > float(tau)] = 1
    code[arr < -float(tau)] = -1
    return code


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

