"""Frozen Final-D4 evaluation for R0 replay."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .eval_full1024 import roc_metrics, write_single_row_csv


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
    G: int,
    reliability: np.ndarray,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=order, burn_in=burn_in)
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(G)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(G)].astype(np.int64, copy=False)


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


def profile_cache_from_config(config: Dict[str, Any]) -> Optional[Path]:
    project_root = Path(config["project_root"]).resolve()
    manifest_path = Path(config.get("final_d4", {}).get("manifest_json", ""))
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            profile = ((manifest.get("source_files") or {}).get("profile_cache"))
            if profile:
                return Path(profile)
        except (OSError, json.JSONDecodeError):
            pass
    default = project_root / "CTM-chaotic" / "Deploy-Refine" / "cache" / "profile_cache.pkl"
    return default if default.exists() else None


def build_reliability_from_profile(profile_cache: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    with profile_cache.open("rb") as handle:
        payload = pickle.load(handle)
    rows = list(payload["profile_rows"])
    conf = np.asarray([float(row["train_confidence_mean"]) for row in rows], dtype=np.float64)
    stability = np.asarray([float(row["train_genuine_stability"]) for row in rows], dtype=np.float64)
    formula = 0.3 * rank_percentile(conf) + 0.7 * rank_percentile(stability)
    selector_reliability = rank_percentile(formula).astype(np.float32)
    return selector_reliability, {
        "source": str(profile_cache),
        "num_profile_rows": int(len(rows)),
        "train_confidence_mean_mean": float(np.mean(conf)),
        "train_genuine_stability_mean": float(np.mean(stability)),
    }


def load_embeddings(npz_path: Path) -> Dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def group_by_user(user_ids: np.ndarray, impression_ids: np.ndarray) -> Dict[str, List[int]]:
    by_user: Dict[str, List[int]] = defaultdict(list)
    for idx, user in enumerate(user_ids):
        by_user[str(user)].append(idx)
    return {
        user: sorted(indices, key=lambda i: (int(impression_ids[i]), i))
        for user, indices in sorted(by_user.items())
        if len(indices) >= 2
    }


def selected_weighted_distance(
    bits: np.ndarray,
    confidence: np.ndarray,
    i: int,
    j: int,
    indices: np.ndarray,
    per_sample_mean_normalization: bool = True,
) -> float:
    ci = confidence[i, indices].astype(np.float32, copy=False)
    cj = confidence[j, indices].astype(np.float32, copy=False)
    if per_sample_mean_normalization:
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
    G: int,
    eta: float,
    order: int,
    burn_in: int,
) -> Dict[str, Any]:
    bits = embeddings >= 0.0
    confidence = np.abs(embeddings).astype(np.float32, copy=False) ** 2.0
    by_user = group_by_user(user_ids, impression_ids)
    positive: List[float] = []
    negative: List[float] = []
    ctm_seed = f"{ctm_master_key(seed_index, seed_prefix)}::{VERSION_ID}"
    for target_user, indices_for_user in by_user.items():
        selected = select_confidence_chaos_bits(
            target_user,
            ctm_seed,
            int(embeddings.shape[1]),
            int(G),
            reliability,
            eta=float(eta),
            order=int(order),
            burn_in=int(burn_in),
        )
        enroll = indices_for_user[0]
        for probe in indices_for_user[1:]:
            positive.append(selected_weighted_distance(bits, confidence, enroll, probe, selected))
        for attacker_user, attacker_indices in by_user.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_indices[1:]:
                negative.append(selected_weighted_distance(bits, confidence, enroll, probe, selected))
    pos = np.asarray(positive, dtype=np.float32)
    neg = np.asarray(negative, dtype=np.float32)
    metrics = roc_metrics(pos, neg)
    threshold = metrics["threshold"]
    fa_count = None
    fr_count = None
    if threshold is not None:
        fa_count = int(np.sum(neg <= float(threshold)))
        fr_count = int(np.sum(pos > float(threshold)))
    return {
        "seed_index": int(seed_index),
        "positive": pos,
        "negative": neg,
        "EER": metrics["EER"],
        "AUC": metrics["AUC"],
        "threshold": threshold,
        "genuine_mean": float(np.mean(pos)) if pos.size else None,
        "impostor_mean": float(np.mean(neg)) if neg.size else None,
        "FA_count": fa_count,
        "FR_count": fr_count,
    }


def evaluate_frozen_d4(
    config: Dict[str, Any],
    embeddings_npz: Path,
    checkpoint: str,
    output_csv: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    unavailable: List[Dict[str, Any]] = []
    fallback_log: List[str] = []
    profile_cache = profile_cache_from_config(config)
    if profile_cache is None or not profile_cache.exists():
        reason = "Final-D4 profile_cache unavailable; dynamic D4 selector cannot be rebuilt."
        unavailable.append({"metric": "stolen_key_eer", "value": None, "reason": reason})
        fallback_log.append(reason)
        row = _empty_row(str(embeddings_npz), checkpoint, reason)
        write_single_row_csv(output_csv, row)
        return row, unavailable, fallback_log

    reliability, reliability_info = build_reliability_from_profile(profile_cache)
    data = load_embeddings(embeddings_npz)
    embeddings = data["embeddings"].astype(np.float32, copy=False)
    user_ids = data["user_ids"].astype(str)
    impression_ids = data["impression_ids"].astype(np.int64)

    final_cfg = config.get("final_d4", {})
    G = int(final_cfg.get("G", 768))
    eta = float(final_cfg.get("eta", 0.04))
    order = int(final_cfg.get("order", 6))
    burn_in = int(final_cfg.get("burn_in", 100))
    seed_prefix = str(final_cfg.get("seed_prefix", "stability"))
    num_seeds = int(final_cfg.get("r0_replay_num_seeds", 100))

    seed_rows = [
        eval_one_seed(embeddings, user_ids, impression_ids, reliability, seed, seed_prefix, G, eta, order, burn_in)
        for seed in range(num_seeds)
    ]
    eers = np.asarray([row["EER"] for row in seed_rows if row["EER"] is not None], dtype=np.float64)
    aucs = np.asarray([row["AUC"] for row in seed_rows if row["AUC"] is not None], dtype=np.float64)
    thresholds = np.asarray([row["threshold"] for row in seed_rows if row["threshold"] is not None], dtype=np.float64)
    genuine_means = np.asarray([row["genuine_mean"] for row in seed_rows if row["genuine_mean"] is not None], dtype=np.float64)
    impostor_means = np.asarray([row["impostor_mean"] for row in seed_rows if row["impostor_mean"] is not None], dtype=np.float64)
    fa_counts = np.asarray([row["FA_count"] for row in seed_rows if row["FA_count"] is not None], dtype=np.float64)
    fr_counts = np.asarray([row["FR_count"] for row in seed_rows if row["FR_count"] is not None], dtype=np.float64)

    source_results = _read_final_d4_source_results(config)
    row = {
        "source": str(embeddings_npz),
        "checkpoint": checkpoint,
        "selected_mask_source": reliability_info["source"],
        "threshold_source": "computed per replay seed from ROC EER threshold",
        "stolen_key_eer": _mean_or_none(eers),
        "threshold": _mean_or_none(thresholds),
        "AUC": _mean_or_none(aucs),
        "genuine_mean": _mean_or_none(genuine_means),
        "impostor_mean": _mean_or_none(impostor_means),
        "gap": None if genuine_means.size == 0 or impostor_means.size == 0 else float(np.mean(impostor_means) - np.mean(genuine_means)),
        "FA_count": _mean_or_none(fa_counts),
        "FR_count": _mean_or_none(fr_counts),
        "corrected_FA_count": None,
        "corrected_FR_count": None,
        "new_FA_count": None,
        "new_FR_count": None,
        "correction_fields_source": "null: R0 replay has no candidate-vs-baseline comparison.",
        "num_replay_seeds": int(num_seeds),
        "seed_prefix": seed_prefix,
        "G": G,
        "eta": eta,
        "order": order,
        "burn_in": burn_in,
        "source_baseline_eer": source_results.get("stability_large100_stolen_key_eer") if source_results else None,
        "source_baseline_file": source_results.get("source") if source_results else None,
    }
    write_single_row_csv(output_csv, row)
    return row, unavailable, fallback_log


def _mean_or_none(values: np.ndarray) -> Optional[float]:
    if values.size == 0:
        return None
    return float(np.mean(values))


def _read_final_d4_source_results(config: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(config.get("final_d4", {}).get("results_json", ""))
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        "source": str(path),
        "stability_large100_stolen_key_eer": data.get("stability_large100_stolen_key_eer"),
        "unknown_key_eer": data.get("unknown_key_eer"),
        "revocation_unlinkability": data.get("revocation_unlinkability"),
    }


def _empty_row(source: str, checkpoint: str, reason: str) -> Dict[str, Any]:
    return {
        "source": source,
        "checkpoint": checkpoint,
        "selected_mask_source": None,
        "threshold_source": None,
        "stolen_key_eer": None,
        "threshold": None,
        "AUC": None,
        "genuine_mean": None,
        "impostor_mean": None,
        "gap": None,
        "FA_count": None,
        "FR_count": None,
        "corrected_FA_count": None,
        "corrected_FR_count": None,
        "new_FA_count": None,
        "new_FR_count": None,
        "correction_fields_source": reason,
    }
