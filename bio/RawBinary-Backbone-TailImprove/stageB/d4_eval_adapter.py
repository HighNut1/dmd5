from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from metric_utils import LoadedEmbeddingSplit, compute_roc_eer_threshold, summarize_array


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
EPS = 1e-6
_CHAOS_CACHE: dict[tuple[str, str, int, int, int], np.ndarray] = {}


@dataclass
class PreparedD4Source:
    binary: np.ndarray
    powered_confidence: np.ndarray
    grouped: dict[str, list[int]]
    attack_probe_indices: dict[str, np.ndarray]
    users: list[str]
    dim: int


@dataclass
class SelectedIndexPack:
    correct: dict[int, dict[str, np.ndarray]]
    revocation: dict[int, dict[str, np.ndarray]]
    unknown: dict[int, dict[str, np.ndarray]]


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


def compute_reliability_score(confidence_mean: np.ndarray, genuine_flip_rate: np.ndarray, *, w_conf: float = 0.3, w_stab: float = 0.7) -> np.ndarray:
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


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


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


def select_confidence_chaos_bits(user_id: str, ctm_seed: str, dim: int, G: int, reliability: np.ndarray, *, eta: float, order: int, burn_in: int) -> np.ndarray:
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


def prepare_d4_source(split_data: LoadedEmbeddingSplit, hard_bits: np.ndarray, confidence_values: np.ndarray, *, confidence_power: float = 2.0) -> PreparedD4Source:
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
    return PreparedD4Source(binary=bits_sorted, powered_confidence=conf_sorted, grouped=grouped, attack_probe_indices=attack_probe_indices, users=sorted(grouped.keys()), dim=int(bits_sorted.shape[1]))


def build_selected_index_pack(users: list[str], reliability: np.ndarray, *, seed_prefix: str = "stability", num_seeds: int = 100, dim: int = 1024, G: int = 768, eta: float = 0.04, order: int = 6, burn_in: int = 100) -> SelectedIndexPack:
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
            correct[int(seed_index)][user_id] = select_confidence_chaos_bits(user_id, f"{base_key}::{VERSION_ID}", int(dim), int(G), rel, eta=float(eta), order=int(order), burn_in=int(burn_in))
            revocation[int(seed_index)][user_id] = select_confidence_chaos_bits(user_id, f"{base_key}::{REVOCATION_VERSION_ID}", int(dim), int(G), rel, eta=float(eta), order=int(order), burn_in=int(burn_in))
            unknown[int(seed_index)][user_id] = select_confidence_chaos_bits(user_id, f"{unknown_key}::{VERSION_ID}::unknown", int(dim), int(G), rel, eta=float(eta), order=int(order), burn_in=int(burn_in))
    return SelectedIndexPack(correct=correct, revocation=revocation, unknown=unknown)


def unweighted_distances(enroll_bits: np.ndarray, probe_bits: np.ndarray) -> np.ndarray:
    if probe_bits.size == 0:
        return np.asarray([], dtype=np.float32)
    return np.mean(probe_bits != enroll_bits[None, :], axis=1).astype(np.float32, copy=False)


def weighted_distances(enroll_bits: np.ndarray, enroll_confidence: np.ndarray, probe_bits: np.ndarray, probe_confidence: np.ndarray) -> np.ndarray:
    if probe_bits.size == 0:
        return np.asarray([], dtype=np.float32)
    mismatch = (probe_bits != enroll_bits[None, :]).astype(np.float32, copy=False)
    weights = np.minimum(probe_confidence, enroll_confidence[None, :]).astype(np.float32, copy=False)
    return (np.sum(mismatch * weights, axis=1) / (np.sum(weights, axis=1) + EPS)).astype(np.float32, copy=False)


def compare_distance_sets(positive_distances: np.ndarray, negative_distances: np.ndarray, negative_name: str) -> dict[str, Any]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    roc = compute_roc_eer_threshold(positive, negative)
    return {
        "positive": summarize_array(positive),
        negative_name: summarize_array(negative),
        "eer": roc["eer"],
        "auc": roc["auc"],
        "eer_threshold": roc["eer_threshold"],
        "margin": float(np.mean(negative) - np.mean(positive)) if positive.size and negative.size else math.nan,
    }


def evaluate_seed_with_pack(source: PreparedD4Source, pack: SelectedIndexPack, *, seed_index: int) -> dict[str, float]:
    unweighted_genuine: list[np.ndarray] = []
    unweighted_impostor: list[np.ndarray] = []
    weighted_genuine: list[np.ndarray] = []
    weighted_impostor: list[np.ndarray] = []
    unknown_attack: list[np.ndarray] = []
    revocation_mated: list[np.ndarray] = []
    for target_user, indices in source.grouped.items():
        enroll_index = indices[0]
        tail = np.asarray(indices[1:], dtype=np.int64)
        attack = source.attack_probe_indices[target_user]
        selected = pack.correct[int(seed_index)][target_user]
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = source.powered_confidence[enroll_index, selected]
        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = source.powered_confidence[tail][:, selected]
            unweighted_genuine.append(unweighted_distances(enroll_bits, tail_bits))
            weighted_genuine.append(weighted_distances(enroll_bits, enroll_conf, tail_bits, tail_conf))
            rev_selected = pack.revocation[int(seed_index)][target_user]
            revocation_mated.append(weighted_distances(enroll_bits, enroll_conf, source.binary[tail][:, rev_selected], source.powered_confidence[tail][:, rev_selected]))
        if attack.size:
            attack_bits = source.binary[attack][:, selected]
            attack_conf = source.powered_confidence[attack][:, selected]
            unweighted_impostor.append(unweighted_distances(enroll_bits, attack_bits))
            weighted_impostor.append(weighted_distances(enroll_bits, enroll_conf, attack_bits, attack_conf))
            unknown_selected = pack.unknown[int(seed_index)][target_user]
            unknown_attack.append(weighted_distances(enroll_bits, enroll_conf, source.binary[attack][:, unknown_selected], source.powered_confidence[attack][:, unknown_selected]))
    ug = np.concatenate(unweighted_genuine).astype(np.float32, copy=False)
    ui = np.concatenate(unweighted_impostor).astype(np.float32, copy=False)
    wg = np.concatenate(weighted_genuine).astype(np.float32, copy=False)
    wi = np.concatenate(weighted_impostor).astype(np.float32, copy=False)
    ua = np.concatenate(unknown_attack).astype(np.float32, copy=False)
    rm = np.concatenate(revocation_mated).astype(np.float32, copy=False)
    unweighted = compare_distance_sets(ug, ui, negative_name="impostor")
    weighted = compare_distance_sets(wg, wi, negative_name="impostor")
    unknown = compare_distance_sets(wg, ua, negative_name="attack")
    stolen = compare_distance_sets(wg, wi, negative_name="attack")
    return {
        "ctm_unweighted_genuine_mean": float(unweighted["positive"]["mean"]),
        "ctm_unweighted_impostor_mean": float(unweighted["impostor"]["mean"]),
        "ctm_unweighted_gap": float(unweighted["impostor"]["mean"] - unweighted["positive"]["mean"]),
        "ctm_unweighted_eer": float(unweighted["eer"]),
        "ctm_weighted_genuine_mean": float(weighted["positive"]["mean"]),
        "ctm_weighted_impostor_mean": float(weighted["impostor"]["mean"]),
        "ctm_weighted_gap": float(weighted["impostor"]["mean"] - weighted["positive"]["mean"]),
        "ctm_weighted_eer": float(weighted["eer"]),
        "unknown_key_eer": float(unknown["eer"]),
        "unknown_key_auc": float(unknown["auc"]),
        "stolen_key_eer": float(stolen["eer"]),
        "stolen_key_auc": float(stolen["auc"]),
        "revocation_unlinkability": float(np.mean(rm) - np.mean(wg)),
    }


def evaluate_large_seed_block(source: PreparedD4Source, reliability: np.ndarray, *, seed_prefix: str = "stability", num_seeds: int = 100, G: int = 768, eta: float = 0.04, order: int = 6, burn_in: int = 100, selected_pack: SelectedIndexPack | None = None) -> tuple[dict[str, float], list[dict[str, float]], SelectedIndexPack]:
    pack = selected_pack or build_selected_index_pack(source.users, reliability, seed_prefix=str(seed_prefix), num_seeds=int(num_seeds), dim=int(source.dim), G=int(G), eta=float(eta), order=int(order), burn_in=int(burn_in))
    seed_rows = [evaluate_seed_with_pack(source, pack, seed_index=seed_index) for seed_index in range(int(num_seeds))]
    keys = list(seed_rows[0].keys())
    aggregate = {key: float(np.mean([float(row[key]) for row in seed_rows])) for key in keys}
    return aggregate, seed_rows, pack
