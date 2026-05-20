from __future__ import annotations

import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"


def protocol_pairs(user_ids: np.ndarray, impression_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_user: dict[str, list[int]] = defaultdict(list)
    for idx, user in enumerate(user_ids.astype(str)):
        by_user[user].append(idx)
    for user, indices in list(by_user.items()):
        by_user[user] = sorted(indices, key=lambda i: (int(impression_ids[i]), i))
    left: list[int] = []
    right: list[int] = []
    y: list[int] = []
    for target_user, indices in by_user.items():
        if len(indices) < 2:
            continue
        enroll = indices[0]
        for probe in indices[1:]:
            left.append(enroll)
            right.append(probe)
            y.append(1)
        for attacker_user, attacker_indices in by_user.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_indices[1:]:
                left.append(enroll)
                right.append(probe)
                y.append(0)
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64), np.asarray(y, dtype=np.int8)


def all_pairs(user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(len(user_ids))
    left, right = np.triu_indices(n, k=1)
    y = (user_ids.astype(str)[left] == user_ids.astype(str)[right]).astype(np.int8)
    return left.astype(np.int64), right.astype(np.int64), y


def roc_metrics_from_distances(distances: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.int8)
    if distances.size == 0 or np.unique(y_true).size < 2:
        return {"EER": None, "AUC": None, "threshold": None, "FAR_at_EER": None, "FRR_at_EER": None}
    y_score = -distances
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        "EER": float(fpr[idx]),
        "AUC": float(auc(fpr, tpr)),
        "threshold": float(-thresholds[idx]),
        "FAR_at_EER": float(fpr[idx]),
        "FRR_at_EER": float(fnr[idx]),
    }


def summarize_protocol(distances: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.int8)
    genuine = distances[y_true == 1]
    impostor = distances[y_true == 0]
    roc = roc_metrics_from_distances(distances, y_true)
    out = {
        "genuine_mean": float(np.mean(genuine)) if genuine.size else None,
        "genuine_std": float(np.std(genuine)) if genuine.size else None,
        "impostor_mean": float(np.mean(impostor)) if impostor.size else None,
        "impostor_std": float(np.std(impostor)) if impostor.size else None,
        "gap": float(np.mean(impostor) - np.mean(genuine)) if genuine.size and impostor.size else None,
        "genuine_p90": float(np.percentile(genuine, 90)) if genuine.size else None,
        "genuine_p95": float(np.percentile(genuine, 95)) if genuine.size else None,
        "impostor_p1": float(np.percentile(impostor, 1)) if impostor.size else None,
        "impostor_p5": float(np.percentile(impostor, 5)) if impostor.size else None,
        "impostor_p10": float(np.percentile(impostor, 10)) if impostor.size else None,
        "num_genuine": int(genuine.size),
        "num_impostor": int(impostor.size),
    }
    out.update(roc)
    return out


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


def chaos_sequence(user_id: str, ctm_seed: str, dim: int, order: int, burn_in: int) -> np.ndarray:
    params = {"order": int(order), "burn_in": int(burn_in)}
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", params)
    return chebyshev_sequence(seed, int(dim), order=order, burn_in=burn_in)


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


def select_confidence_chaos_bits(user_id: str, ctm_seed: str, dim: int, g_count: int, reliability: np.ndarray, eta: float, order: int, burn_in: int) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=order, burn_in=burn_in)
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)


def selected_indices_by_user(user_ids: np.ndarray, config: dict[str, Any], dim: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    final_cfg = json.loads(Path(config["final_d4_config"]).read_text(encoding="utf-8")).get("final_d4", {})
    g_count = int(final_cfg.get("G", 768))
    eta = float(final_cfg.get("eta", 0.04))
    order = int(final_cfg.get("order", 6))
    burn_in = int(final_cfg.get("burn_in", 100))
    seed_prefix = str(config.get("d4_seed_prefix") or final_cfg.get("seed_prefix", "stability"))
    seed_index = int(config.get("selected_seed_index", 0))
    ctm_seed = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{seed_index:03d}::{VERSION_ID}"
    reliability, info = build_reliability_from_profile(Path(config["profile_cache"]))
    out: dict[str, np.ndarray] = {}
    for user in sorted(set(user_ids.astype(str))):
        out[user] = select_confidence_chaos_bits(user, ctm_seed, int(dim), int(g_count), reliability, eta, order, burn_in)
    info.update({"G": g_count, "eta": eta, "order": order, "burn_in": burn_in, "seed_prefix": seed_prefix, "seed_index": seed_index, "ctm_seed": ctm_seed})
    return out, info


def compute_distance(
    z: np.ndarray,
    user_ids: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    spec: dict[str, Any],
    selected_by_user: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    rep = spec["representation_type"]
    selected = bool(spec.get("selected_dims_used", False))
    users = user_ids.astype(str)
    if rep == "hard_binary_sign":
        bits = z >= 0.0
        return _hamming(bits, users, left, right, selected_by_user if selected else None), float(spec.get("effective_dim", z.shape[1]))
    if rep == "soft_tanh_beta":
        beta = float(spec["beta"])
        soft = np.tanh(beta * z).astype(np.float32, copy=False)
        return _soft_distance(soft, users, left, right, selected_by_user if selected else None), float(spec.get("effective_dim", z.shape[1]))
    if rep in {"continuous_raw_cosine", "continuous_l2norm_cosine"}:
        return _cosine_distance(z.astype(np.float32, copy=False), users, left, right, selected_by_user if selected else None), float(spec.get("effective_dim", z.shape[1]))
    if rep == "continuous_euclidean":
        return _euclidean_distance(z.astype(np.float32, copy=False), users, left, right, selected_by_user if selected else None), float(spec.get("effective_dim", z.shape[1]))
    if rep == "confidence_weighted_hamming":
        return _weighted_hamming(z.astype(np.float32, copy=False), users, left, right, float(spec["w_max"]), selected_by_user if selected else None)
    if rep == "ternary_code":
        return _ternary_distance(z.astype(np.float32, copy=False), users, left, right, float(spec["tau"]), selected_by_user if selected else None)
    raise ValueError(f"unknown representation: {rep}")


def _grouped_indices(users: np.ndarray, left: np.ndarray) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for pos, idx in enumerate(left):
        groups[str(users[idx])].append(pos)
    return {key: np.asarray(val, dtype=np.int64) for key, val in groups.items()}


def _hamming(bits: np.ndarray, users: np.ndarray, left: np.ndarray, right: np.ndarray, selected: dict[str, np.ndarray] | None) -> np.ndarray:
    if selected is None:
        return np.mean(bits[left] != bits[right], axis=1, dtype=np.float32)
    out = np.empty(left.shape[0], dtype=np.float32)
    for user, positions in _grouped_indices(users, left).items():
        sel = selected[user]
        out[positions] = np.mean(bits[left[positions]][:, sel] != bits[right[positions]][:, sel], axis=1, dtype=np.float32)
    return out


def _soft_distance(soft: np.ndarray, users: np.ndarray, left: np.ndarray, right: np.ndarray, selected: dict[str, np.ndarray] | None) -> np.ndarray:
    if selected is None:
        return np.mean((1.0 - soft[left] * soft[right]) * 0.5, axis=1, dtype=np.float32)
    out = np.empty(left.shape[0], dtype=np.float32)
    for user, positions in _grouped_indices(users, left).items():
        sel = selected[user]
        out[positions] = np.mean((1.0 - soft[left[positions]][:, sel] * soft[right[positions]][:, sel]) * 0.5, axis=1, dtype=np.float32)
    return out


def _cosine_distance(z: np.ndarray, users: np.ndarray, left: np.ndarray, right: np.ndarray, selected: dict[str, np.ndarray] | None) -> np.ndarray:
    if selected is None:
        a = z[left]
        b = z[right]
        denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8)
        return (1.0 - np.sum(a * b, axis=1) / denom).astype(np.float32)
    out = np.empty(left.shape[0], dtype=np.float32)
    for user, positions in _grouped_indices(users, left).items():
        sel = selected[user]
        a = z[left[positions]][:, sel]
        b = z[right[positions]][:, sel]
        denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8)
        out[positions] = (1.0 - np.sum(a * b, axis=1) / denom).astype(np.float32)
    return out


def _euclidean_distance(z: np.ndarray, users: np.ndarray, left: np.ndarray, right: np.ndarray, selected: dict[str, np.ndarray] | None) -> np.ndarray:
    if selected is None:
        return np.sqrt(np.mean((z[left] - z[right]) ** 2, axis=1, dtype=np.float32)).astype(np.float32)
    out = np.empty(left.shape[0], dtype=np.float32)
    for user, positions in _grouped_indices(users, left).items():
        sel = selected[user]
        out[positions] = np.sqrt(np.mean((z[left[positions]][:, sel] - z[right[positions]][:, sel]) ** 2, axis=1, dtype=np.float32)).astype(np.float32)
    return out


def _weighted_hamming(z: np.ndarray, users: np.ndarray, left: np.ndarray, right: np.ndarray, w_max: float, selected: dict[str, np.ndarray] | None) -> tuple[np.ndarray, float]:
    bits = z >= 0.0
    if selected is None:
        weights = np.minimum(np.abs(z[left]), np.abs(z[right]))
        weights = np.clip(weights, 0.0, float(w_max))
        mismatch = bits[left] != bits[right]
        dist = np.sum(weights * mismatch, axis=1) / np.maximum(np.sum(weights, axis=1), 1e-8)
        return dist.astype(np.float32), float(z.shape[1])
    out = np.empty(left.shape[0], dtype=np.float32)
    dims: list[int] = []
    for user, positions in _grouped_indices(users, left).items():
        sel = selected[user]
        dims.append(int(sel.size))
        weights = np.minimum(np.abs(z[left[positions]][:, sel]), np.abs(z[right[positions]][:, sel]))
        weights = np.clip(weights, 0.0, float(w_max))
        mismatch = bits[left[positions]][:, sel] != bits[right[positions]][:, sel]
        out[positions] = (np.sum(weights * mismatch, axis=1) / np.maximum(np.sum(weights, axis=1), 1e-8)).astype(np.float32)
    return out, float(np.mean(dims)) if dims else 0.0


def _ternary_distance(z: np.ndarray, users: np.ndarray, left: np.ndarray, right: np.ndarray, tau: float, selected: dict[str, np.ndarray] | None) -> tuple[np.ndarray, float]:
    code = np.where(np.abs(z) < float(tau), 0, np.where(z >= 0.0, 1, -1)).astype(np.int8)
    if selected is None:
        a = code[left]
        b = code[right]
        valid = (a != 0) & (b != 0)
        denom = np.sum(valid, axis=1)
        mismatch = (a != b) & valid
        dist = np.sum(mismatch, axis=1) / np.maximum(denom, 1)
        dist = np.where(denom > 0, dist, 0.5)
        return dist.astype(np.float32), float(np.mean(denom))
    out = np.empty(left.shape[0], dtype=np.float32)
    counts: list[np.ndarray] = []
    for user, positions in _grouped_indices(users, left).items():
        sel = selected[user]
        a = code[left[positions]][:, sel]
        b = code[right[positions]][:, sel]
        valid = (a != 0) & (b != 0)
        denom = np.sum(valid, axis=1)
        mismatch = (a != b) & valid
        dist = np.sum(mismatch, axis=1) / np.maximum(denom, 1)
        out[positions] = np.where(denom > 0, dist, 0.5).astype(np.float32)
        counts.append(denom)
    avg = float(np.mean(np.concatenate(counts))) if counts else 0.0
    return out, avg
