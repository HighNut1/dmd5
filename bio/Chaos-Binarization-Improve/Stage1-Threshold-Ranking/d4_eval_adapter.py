from __future__ import annotations

import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from embedding_loader import LoadedEmbeddingSplit
from metric_utils import compute_roc_eer_threshold, summarize_array
from reliability_utils import (
    REVOCATION_VERSION_ID,
    VERSION_ID,
    ctm_master_key,
    select_confidence_chaos_bits,
)


EPS = 1e-6


@dataclass
class PreparedD4Source:
    q_values: np.ndarray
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


def _compute_seed_selection_payload(
    seed_index: int,
    users: list[str],
    reliability: np.ndarray,
    seed_prefix: str,
    dim: int,
    G: int,
    eta: float,
    order: int,
    burn_in: int,
) -> tuple[int, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    key = ctm_master_key(int(seed_index), str(seed_prefix), unknown=False)
    unknown_key = ctm_master_key(int(seed_index), str(seed_prefix), unknown=True)
    correct: dict[str, np.ndarray] = {}
    revocation: dict[str, np.ndarray] = {}
    unknown: dict[str, np.ndarray] = {}
    for user_id in users:
        correct[user_id] = select_confidence_chaos_bits(
            user_id,
            f"{key}::{VERSION_ID}",
            int(dim),
            int(G),
            reliability,
            eta=float(eta),
            order=int(order),
            burn_in=int(burn_in),
        )
        revocation[user_id] = select_confidence_chaos_bits(
            user_id,
            f"{key}::{REVOCATION_VERSION_ID}",
            int(dim),
            int(G),
            reliability,
            eta=float(eta),
            order=int(order),
            burn_in=int(burn_in),
        )
        unknown[user_id] = select_confidence_chaos_bits(
            user_id,
            f"{unknown_key}::{VERSION_ID}::unknown",
            int(dim),
            int(G),
            reliability,
            eta=float(eta),
            order=int(order),
            burn_in=int(burn_in),
        )
    return int(seed_index), correct, revocation, unknown


def _compute_seed_selection_payload_star(
    args: tuple[int, list[str], np.ndarray, str, int, int, float, int, int],
) -> tuple[int, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    return _compute_seed_selection_payload(*args)


def sanitize_confidence(confidence: np.ndarray, confidence_power: float = 2.0) -> np.ndarray:
    conf = np.abs(np.asarray(confidence, dtype=np.float32))
    conf = np.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.clip(conf, a_min=EPS, a_max=None)
    conf = conf / (np.mean(conf, axis=1, keepdims=True) + EPS)
    conf = np.clip(conf, a_min=EPS, a_max=None)
    return np.power(conf, float(confidence_power)).astype(np.float32, copy=False)


def prepare_d4_source(
    split_data: LoadedEmbeddingSplit,
    q_values: np.ndarray,
    hard_bits: np.ndarray,
    confidence_values: np.ndarray,
    *,
    confidence_power: float = 2.0,
) -> PreparedD4Source:
    if split_data.user_ids is None:
        raise ValueError("split_data.user_ids is required for D4 evaluation")
    order_ids = split_data.order_ids if split_data.order_ids is not None else np.arange(split_data.num_samples, dtype=np.int64)
    paths = split_data.paths if split_data.paths is not None else np.asarray(["" for _ in range(split_data.num_samples)], dtype=object)
    order = sorted(
        range(split_data.num_samples),
        key=lambda idx: (str(split_data.user_ids[idx]), int(order_ids[idx]), str(paths[idx]), int(idx)),
    )

    q_sorted = np.asarray(q_values, dtype=np.float32)[order]
    bits_sorted = np.asarray(hard_bits, dtype=np.uint8)[order]
    conf_sorted = sanitize_confidence(np.asarray(confidence_values, dtype=np.float32)[order], confidence_power=confidence_power)
    user_sorted = np.asarray(split_data.user_ids, dtype=object)[order]
    order_sorted = np.asarray(order_ids, dtype=np.int64)[order]

    grouped: dict[str, list[int]] = {}
    for idx, user_id in enumerate(user_sorted.tolist()):
        grouped.setdefault(str(user_id), []).append(idx)
    grouped = {
        user_id: sorted(indices, key=lambda item: int(order_sorted[item]))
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

    return PreparedD4Source(
        q_values=q_sorted,
        binary=bits_sorted,
        powered_confidence=conf_sorted,
        grouped=grouped,
        attack_probe_indices=attack_probe_indices,
        users=sorted(grouped.keys()),
        dim=int(bits_sorted.shape[1]),
    )


def compare_distance_sets(
    positive_distances: np.ndarray,
    negative_distances: np.ndarray,
    negative_name: str = "impostor",
) -> dict[str, Any]:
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


def unweighted_distances(enroll_bits: np.ndarray, probe_bits: np.ndarray) -> np.ndarray:
    if probe_bits.size == 0:
        return np.asarray([], dtype=np.float32)
    return np.mean(probe_bits != enroll_bits[None, :], axis=1).astype(np.float32, copy=False)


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


def _selected_indices(
    cache: dict[tuple[str, str, str], np.ndarray],
    *,
    target_user: str,
    version_id: str,
    ctm_key: str,
    dim: int,
    G: int,
    reliability: np.ndarray,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    key = (str(target_user), str(version_id), str(ctm_key))
    if key not in cache:
        ctm_seed = f"{ctm_key}::{version_id}"
        cache[key] = select_confidence_chaos_bits(
            target_user,
            ctm_seed,
            int(dim),
            int(G),
            reliability,
            eta=float(eta),
            order=int(order),
            burn_in=int(burn_in),
        )
    return cache[key]


def evaluate_seed(
    source: PreparedD4Source,
    reliability: np.ndarray,
    *,
    seed_index: int,
    seed_prefix: str,
    G: int,
    eta: float,
    order: int,
    burn_in: int,
) -> dict[str, float]:
    key = ctm_master_key(int(seed_index), str(seed_prefix), unknown=False)
    unknown_key = ctm_master_key(int(seed_index), str(seed_prefix), unknown=True)
    index_cache: dict[tuple[str, str, str], np.ndarray] = {}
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

        selected = _selected_indices(
            index_cache,
            target_user=target_user,
            version_id=VERSION_ID,
            ctm_key=key,
            dim=source.dim,
            G=G,
            reliability=reliability,
            eta=eta,
            order=order,
            burn_in=burn_in,
        )
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = source.powered_confidence[enroll_index, selected]

        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = source.powered_confidence[tail][:, selected]
            unweighted_genuine.append(unweighted_distances(enroll_bits, tail_bits))
            weighted_genuine.append(weighted_distances(enroll_bits, enroll_conf, tail_bits, tail_conf))

            rev_selected = _selected_indices(
                index_cache,
                target_user=target_user,
                version_id=REVOCATION_VERSION_ID,
                ctm_key=key,
                dim=source.dim,
                G=G,
                reliability=reliability,
                eta=eta,
                order=order,
                burn_in=burn_in,
            )
            revocation_mated.append(
                weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[tail][:, rev_selected],
                    source.powered_confidence[tail][:, rev_selected],
                )
            )

        if attack.size:
            attack_bits = source.binary[attack][:, selected]
            attack_conf = source.powered_confidence[attack][:, selected]
            unweighted_impostor.append(unweighted_distances(enroll_bits, attack_bits))
            weighted_impostor.append(weighted_distances(enroll_bits, enroll_conf, attack_bits, attack_conf))

            unknown_selected = _selected_indices(
                index_cache,
                target_user=target_user,
                version_id=f"{VERSION_ID}::unknown",
                ctm_key=unknown_key,
                dim=source.dim,
                G=G,
                reliability=reliability,
                eta=eta,
                order=order,
                burn_in=burn_in,
            )
            unknown_attack.append(
                weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[attack][:, unknown_selected],
                    source.powered_confidence[attack][:, unknown_selected],
                )
            )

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


def precompute_selected_index_pack(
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
    seed_count = int(num_seeds)
    worker_args = [
        (
            int(seed_index),
            list(users),
            np.asarray(reliability, dtype=np.float32),
            str(seed_prefix),
            int(dim),
            int(G),
            float(eta),
            int(order),
            int(burn_in),
        )
        for seed_index in range(seed_count)
    ]
    max_workers = min(seed_count, max(1, min(8, os.cpu_count() or 1)))
    if max_workers >= 2:
        try:
            with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("fork")) as executor:
                payloads = list(executor.map(_compute_seed_selection_payload_star, worker_args))
        except Exception:
            payloads = [_compute_seed_selection_payload_star(args) for args in worker_args]
    else:
        payloads = [_compute_seed_selection_payload_star(args) for args in worker_args]

    for seed_index, correct_rows, revocation_rows, unknown_rows in payloads:
        correct[int(seed_index)] = correct_rows
        revocation[int(seed_index)] = revocation_rows
        unknown[int(seed_index)] = unknown_rows
    return SelectedIndexPack(correct=correct, revocation=revocation, unknown=unknown)


def evaluate_seed_with_pack(
    source: PreparedD4Source,
    pack: SelectedIndexPack,
    *,
    seed_index: int,
) -> dict[str, float]:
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
            revocation_mated.append(
                weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[tail][:, rev_selected],
                    source.powered_confidence[tail][:, rev_selected],
                )
            )

        if attack.size:
            attack_bits = source.binary[attack][:, selected]
            attack_conf = source.powered_confidence[attack][:, selected]
            unweighted_impostor.append(unweighted_distances(enroll_bits, attack_bits))
            weighted_impostor.append(weighted_distances(enroll_bits, enroll_conf, attack_bits, attack_conf))
            unknown_selected = pack.unknown[int(seed_index)][target_user]
            unknown_attack.append(
                weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[attack][:, unknown_selected],
                    source.powered_confidence[attack][:, unknown_selected],
                )
            )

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


def aggregate_seed_rows(seed_rows: list[dict[str, float]]) -> dict[str, float]:
    keys = list(seed_rows[0].keys())
    return {key: float(np.mean([float(row[key]) for row in seed_rows])) for key in keys}


def evaluate_large_seed_block(
    source: PreparedD4Source,
    reliability: np.ndarray,
    *,
    seed_prefix: str = "stability",
    num_seeds: int = 100,
    G: int = 768,
    eta: float = 0.04,
    order: int = 6,
    burn_in: int = 100,
    selected_pack: SelectedIndexPack | None = None,
) -> tuple[dict[str, float], list[dict[str, float]], SelectedIndexPack]:
    pack = selected_pack or precompute_selected_index_pack(
        source.users,
        reliability,
        seed_prefix=str(seed_prefix),
        num_seeds=int(num_seeds),
        dim=int(source.dim),
        G=int(G),
        eta=float(eta),
        order=int(order),
        burn_in=int(burn_in),
    )
    seed_rows = [evaluate_seed_with_pack(source, pack, seed_index=seed_index) for seed_index in range(int(num_seeds))]
    aggregate = aggregate_seed_rows(seed_rows)
    return aggregate, seed_rows, pack


def selected_metric_means(
    metric_arrays: dict[str, np.ndarray],
    users: list[str],
    reliability: np.ndarray,
    *,
    seed_prefix: str = "stability",
    num_seeds: int = 100,
    G: int = 768,
    eta: float = 0.04,
    order: int = 6,
    burn_in: int = 100,
    selected_pack: SelectedIndexPack | None = None,
) -> dict[str, float]:
    pack = selected_pack or precompute_selected_index_pack(
        users,
        reliability,
        seed_prefix=str(seed_prefix),
        num_seeds=int(num_seeds),
        dim=int(next(iter(metric_arrays.values())).shape[0]),
        G=int(G),
        eta=float(eta),
        order=int(order),
        burn_in=int(burn_in),
    )
    collected: dict[str, list[np.ndarray]] = {name: [] for name in metric_arrays}
    for seed_index in range(int(num_seeds)):
        for user_id in users:
            selected = pack.correct[int(seed_index)][str(user_id)]
            for name, arr in metric_arrays.items():
                collected[name].append(np.asarray(arr, dtype=np.float64)[selected])
    summary: dict[str, float] = {}
    for name, chunks in collected.items():
        merged = np.concatenate(chunks).astype(np.float64, copy=False) if chunks else np.asarray([], dtype=np.float64)
        summary[name] = float(np.mean(merged)) if merged.size else math.nan
    return summary
