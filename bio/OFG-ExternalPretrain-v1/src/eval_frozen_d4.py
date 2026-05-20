from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .eval_full1024 import roc_metrics


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "null"
    return value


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


def select_confidence_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    g_count: int,
    reliability: np.ndarray,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=order, burn_in=burn_in)
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)


def ctm_master_key(seed_index: int, seed_prefix: str) -> str:
    return f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"


def build_reliability_from_profile(profile_cache: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with profile_cache.open("rb") as handle:
        payload = pickle.load(handle)
    rows = list(payload["profile_rows"])
    conf = np.asarray([float(row["train_confidence_mean"]) for row in rows], dtype=np.float64)
    stability = np.asarray([float(row["train_genuine_stability"]) for row in rows], dtype=np.float64)
    formula = 0.3 * rank_percentile(conf) + 0.7 * rank_percentile(stability)
    selector_reliability = rank_percentile(formula).astype(np.float32)
    return selector_reliability, {"source": str(profile_cache), "num_profile_rows": int(len(rows))}


def load_embeddings(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def group_by_user(user_ids: np.ndarray, impression_ids: np.ndarray) -> dict[str, list[int]]:
    by_user: dict[str, list[int]] = defaultdict(list)
    for idx, user in enumerate(user_ids):
        by_user[str(user)].append(idx)
    return {
        user: sorted(indices, key=lambda i: (int(impression_ids[i]), i))
        for user, indices in sorted(by_user.items())
        if len(indices) >= 2
    }


def selected_weighted_distance(bits: np.ndarray, confidence: np.ndarray, i: int, j: int, indices: np.ndarray) -> float:
    ci = confidence[i, indices].astype(np.float32, copy=False)
    cj = confidence[j, indices].astype(np.float32, copy=False)
    ci = ci / float(np.mean(ci) + 1e-6)
    cj = cj / float(np.mean(cj) + 1e-6)
    weights = np.minimum(ci, cj)
    mismatch = (bits[i, indices] != bits[j, indices]).astype(np.float32, copy=False)
    return float(np.sum(mismatch * weights) / float(np.sum(weights) + 1e-6))


def eval_one_seed(
    embeddings: np.ndarray,
    user_ids: np.ndarray,
    impression_ids: np.ndarray,
    reliability: np.ndarray,
    seed_index: int,
    seed_prefix: str,
    g_count: int,
    eta: float,
    order: int,
    burn_in: int,
    baseline_embeddings: np.ndarray | None = None,
) -> dict[str, Any]:
    bits = embeddings >= 0.0
    confidence = np.abs(embeddings).astype(np.float32, copy=False) ** 2.0
    base_bits = baseline_embeddings >= 0.0 if baseline_embeddings is not None else None
    base_conf = np.abs(baseline_embeddings).astype(np.float32, copy=False) ** 2.0 if baseline_embeddings is not None else None
    by_user = group_by_user(user_ids, impression_ids)
    positive: list[float] = []
    negative: list[float] = []
    pair_keys: list[tuple[str, str, int, int]] = []
    base_distances: list[float] = []
    ctm_seed = f"{ctm_master_key(seed_index, seed_prefix)}::{VERSION_ID}"
    for target_user, indices_for_user in by_user.items():
        selected = select_confidence_chaos_bits(target_user, ctm_seed, int(embeddings.shape[1]), int(g_count), reliability, eta, order, burn_in)
        enroll = indices_for_user[0]
        for probe in indices_for_user[1:]:
            positive.append(selected_weighted_distance(bits, confidence, enroll, probe, selected))
            pair_keys.append(("genuine", target_user, int(enroll), int(probe)))
            if base_bits is not None and base_conf is not None:
                base_distances.append(selected_weighted_distance(base_bits, base_conf, enroll, probe, selected))
        for attacker_user, attacker_indices in by_user.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_indices[1:]:
                negative.append(selected_weighted_distance(bits, confidence, enroll, probe, selected))
                pair_keys.append(("impostor", f"{target_user}->{attacker_user}", int(enroll), int(probe)))
                if base_bits is not None and base_conf is not None:
                    base_distances.append(selected_weighted_distance(base_bits, base_conf, enroll, probe, selected))
    pos = np.asarray(positive, dtype=np.float32)
    neg = np.asarray(negative, dtype=np.float32)
    distances = np.concatenate([pos, neg]).astype(np.float32)
    metrics = roc_metrics(pos, neg)
    threshold = metrics["threshold"]
    fa_set: set[tuple[str, str, int, int]] = set()
    fr_set: set[tuple[str, str, int, int]] = set()
    base_fa_set: set[tuple[str, str, int, int]] = set()
    base_fr_set: set[tuple[str, str, int, int]] = set()
    if threshold is not None:
        for key, dist in zip(pair_keys, distances):
            if key[0] == "impostor" and float(dist) <= float(threshold):
                fa_set.add(key)
            if key[0] == "genuine" and float(dist) > float(threshold):
                fr_set.add(key)
        if base_distances:
            for key, dist in zip(pair_keys, base_distances):
                if key[0] == "impostor" and float(dist) <= float(threshold):
                    base_fa_set.add(key)
                if key[0] == "genuine" and float(dist) > float(threshold):
                    base_fr_set.add(key)
    return {
        "seed_index": int(seed_index),
        "EER": metrics["EER"],
        "AUC": metrics["AUC"],
        "threshold": threshold,
        "genuine_mean": float(np.mean(pos)) if pos.size else None,
        "impostor_mean": float(np.mean(neg)) if neg.size else None,
        "FA_count": len(fa_set),
        "FR_count": len(fr_set),
        "new_FA_count": len(fa_set - base_fa_set) if base_distances else 0,
        "corrected_FA_count": len(base_fa_set - fa_set) if base_distances else 0,
        "new_FR_count": len(fr_set - base_fr_set) if base_distances else 0,
        "corrected_FR_count": len(base_fr_set - fr_set) if base_distances else 0,
    }


def mean_or_none(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def evaluate_frozen_d4(group: str, checkpoint_tag: str, test_embeddings_npz: Path, config: dict[str, Any], baseline_npz: Path | None = None) -> dict[str, Any]:
    final_cfg = json.loads(Path(config["final_d4_config"]).read_text(encoding="utf-8")).get("final_d4", {})
    g_count = int(final_cfg.get("G", 768))
    eta = float(final_cfg.get("eta", 0.04))
    order = int(final_cfg.get("order", 6))
    burn_in = int(final_cfg.get("burn_in", 100))
    seed_prefix = str(config.get("d4_seed_prefix") or final_cfg.get("seed_prefix", "stability"))
    num_seeds = int(config.get("d4_num_seeds", final_cfg.get("r0_replay_num_seeds", 100)))
    reliability, reliability_info = build_reliability_from_profile(Path(config["profile_cache"]))
    data = load_embeddings(test_embeddings_npz)
    embeddings = data["prebinary_z"].astype(np.float32, copy=False)
    user_ids = data["user_ids"].astype(str)
    impression_ids = data["impression_ids"].astype(np.int64)
    baseline_embeddings = None
    if baseline_npz is not None and Path(baseline_npz).exists():
        baseline_embeddings = load_embeddings(Path(baseline_npz))["prebinary_z"].astype(np.float32, copy=False)
    seed_rows = [
        eval_one_seed(embeddings, user_ids, impression_ids, reliability, seed, seed_prefix, g_count, eta, order, burn_in, baseline_embeddings)
        for seed in range(num_seeds)
    ]
    row = {
        "group": group,
        "checkpoint_tag": checkpoint_tag,
        "source": str(test_embeddings_npz),
        "selected_mask_source": reliability_info["source"],
        "frozen_d4_eer": mean_or_none([r["EER"] for r in seed_rows]),
        "threshold": mean_or_none([r["threshold"] for r in seed_rows]),
        "AUC": mean_or_none([r["AUC"] for r in seed_rows]),
        "genuine_mean": mean_or_none([r["genuine_mean"] for r in seed_rows]),
        "impostor_mean": mean_or_none([r["impostor_mean"] for r in seed_rows]),
        "gap": None,
        "FA_count": mean_or_none([r["FA_count"] for r in seed_rows]),
        "FR_count": mean_or_none([r["FR_count"] for r in seed_rows]),
        "corrected_FA_count": mean_or_none([r["corrected_FA_count"] for r in seed_rows]),
        "new_FA_count": mean_or_none([r["new_FA_count"] for r in seed_rows]),
        "corrected_FR_count": mean_or_none([r["corrected_FR_count"] for r in seed_rows]),
        "new_FR_count": mean_or_none([r["new_FR_count"] for r in seed_rows]),
        "num_replay_seeds": num_seeds,
        "G": g_count,
        "eta": eta,
        "order": order,
        "burn_in": burn_in,
    }
    if row["genuine_mean"] is not None and row["impostor_mean"] is not None:
        row["gap"] = float(row["impostor_mean"] - row["genuine_mean"])
    append_csv(
        Path(config["experiment_root"]) / "results" / "frozen_d4_eval.csv",
        row,
        ["group", "checkpoint_tag", "source", "selected_mask_source", "frozen_d4_eer", "threshold", "AUC", "genuine_mean", "impostor_mean", "gap", "FA_count", "FR_count", "corrected_FA_count", "new_FA_count", "corrected_FR_count", "new_FR_count", "num_replay_seeds", "G", "eta", "order", "burn_in"],
    )
    return row

