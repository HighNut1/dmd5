from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np

from build_multimask_templates import ROOT, minmax_normalize, percentile_normalize, write_csv, write_json


def _compute_genuine_flip_rates(hard_pm1: np.ndarray, grouped: dict[str, list[int]], max_pairs: int, seed: int) -> tuple[np.ndarray, int, bool]:
    rng = np.random.default_rng(int(seed))
    dim = int(hard_pm1.shape[1])
    diff_sum = np.zeros(dim, dtype=np.float64)
    pair_count = 0
    sampled = False
    for fid in sorted(grouped):
        indices = grouped[fid]
        all_pairs = list(combinations(indices, 2))
        if not all_pairs:
            continue
        if len(all_pairs) > max_pairs:
            sampled = True
            choice = rng.choice(np.arange(len(all_pairs)), size=int(max_pairs), replace=False)
            pairs = [all_pairs[int(i)] for i in choice.tolist()]
        else:
            pairs = all_pairs
        left = np.asarray([p[0] for p in pairs], dtype=np.int64)
        right = np.asarray([p[1] for p in pairs], dtype=np.int64)
        diff_sum += np.sum(hard_pm1[left] != hard_pm1[right], axis=0, dtype=np.float64)
        pair_count += int(left.size)
    return (diff_sum / float(pair_count) if pair_count else diff_sum), int(pair_count), bool(sampled)


def _sample_impostor_pairs(finger_ids: np.ndarray, max_pairs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    n = int(finger_ids.shape[0])
    pairs: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(max_pairs * 30, 10000)
    while len(pairs) < int(max_pairs) and attempts < max_attempts:
        a = int(rng.integers(0, n))
        b = int(rng.integers(0, n - 1))
        if b >= a:
            b += 1
        if str(finger_ids[a]) == str(finger_ids[b]):
            attempts += 1
            continue
        left, right = (a, b) if a < b else (b, a)
        pairs.add((left, right))
        attempts += 1
    return np.asarray(sorted(pairs), dtype=np.int64)


def _compute_impostor_flip_rates(hard_pm1: np.ndarray, finger_ids: np.ndarray, max_pairs: int, seed: int) -> tuple[np.ndarray, int]:
    pairs = _sample_impostor_pairs(finger_ids, max_pairs=max_pairs, seed=seed)
    dim = int(hard_pm1.shape[1])
    diff_sum = np.zeros(dim, dtype=np.float64)
    for start in range(0, int(pairs.shape[0]), 4096):
        batch = pairs[start : start + 4096]
        diff_sum += np.sum(hard_pm1[batch[:, 0]] != hard_pm1[batch[:, 1]], axis=0, dtype=np.float64)
    return (diff_sum / float(pairs.shape[0]) if pairs.size else diff_sum), int(pairs.shape[0])


def _ctm_weight_from_profile(profile_rows: list[dict[str, Any]] | None, num_bits: int) -> np.ndarray:
    out = np.full(num_bits, np.nan, dtype=np.float64)
    if not profile_rows:
        return out
    for row in profile_rows:
        idx = int(row.get("bit_index", -1))
        if 0 <= idx < num_bits:
            if "selector_reliability" in row:
                out[idx] = float(row["selector_reliability"])
            elif "train_stable_discriminative_score" in row:
                out[idx] = float(row["train_stable_discriminative_score"])
    return out


def compute_bit_quality(resources: dict[str, Any], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train = resources["train"]
    test = resources["test"]
    max_genuine_per_finger = int(config.get("bit_quality_max_genuine_pairs_per_finger", 200000))
    max_impostor = int(config.get("bit_quality_max_impostor_pairs", 200000))
    seed = int(config.get("random_seed", 20260520))
    hard = train.hard_pm1
    num_bits = int(hard.shape[1])
    genuine_flip, genuine_pairs, genuine_sampled = _compute_genuine_flip_rates(hard, train.grouped, max_genuine_per_finger, seed)
    impostor_flip, impostor_pairs = _compute_impostor_flip_rates(hard, train.finger_ids, max_impostor, seed)
    stability = 1.0 - genuine_flip
    quality_gap = impostor_flip - genuine_flip
    quality_gap_norm = minmax_normalize(quality_gap)
    p_plus = np.mean(hard == 1, axis=0)
    balance = np.clip(1.0 - 2.0 * np.abs(p_plus - 0.5), 0.0, 1.0)
    if train.z is not None:
        abs_z = np.abs(train.z)
        confidence_raw = np.mean(abs_z, axis=0)
        confidence = percentile_normalize(confidence_raw)
        near_zero_ratio = np.mean(abs_z < 0.1, axis=0)
    else:
        confidence_raw = np.full(num_bits, np.nan, dtype=np.float64)
        confidence = np.full(num_bits, np.nan, dtype=np.float64)
        near_zero_ratio = np.full(num_bits, np.nan, dtype=np.float64)
    ctm_weight = _ctm_weight_from_profile(resources.get("profile_rows"), num_bits)
    ctm_weight_norm = minmax_normalize(ctm_weight)

    components = {
        "stability": (0.30, stability),
        "quality_gap_norm": (0.30, quality_gap_norm),
        "balance": (0.15, balance),
        "confidence": (0.15, confidence),
        "ctm_weight_norm": (0.10, ctm_weight_norm),
    }
    missing_components = [name for name, (_, arr) in components.items() if not np.isfinite(arr).any()]
    quality_score = np.zeros(num_bits, dtype=np.float64)
    weight_sum = np.zeros(num_bits, dtype=np.float64)
    for _, (weight, arr) in components.items():
        finite = np.isfinite(arr)
        quality_score[finite] += float(weight) * arr[finite]
        weight_sum[finite] += float(weight)
    quality_score = np.divide(quality_score, weight_sum, out=np.full(num_bits, np.nan), where=weight_sum > 0)
    order = np.argsort(-np.nan_to_num(quality_score, nan=-1.0), kind="mergesort")
    ranks = np.empty(num_bits, dtype=np.int64)
    ranks[order] = np.arange(1, num_bits + 1)

    rows: list[dict[str, Any]] = []
    for idx in range(num_bits):
        rows.append(
            {
                "bit_idx": int(idx),
                "genuine_flip_rate": float(genuine_flip[idx]),
                "stability": float(stability[idx]),
                "impostor_flip_rate": float(impostor_flip[idx]),
                "quality_gap": float(quality_gap[idx]),
                "quality_gap_norm": float(quality_gap_norm[idx]),
                "balance": float(balance[idx]),
                "confidence": float(confidence[idx]) if math.isfinite(float(confidence[idx])) else math.nan,
                "near_zero_ratio": float(near_zero_ratio[idx]) if math.isfinite(float(near_zero_ratio[idx])) else math.nan,
                "ctm_weight": float(ctm_weight[idx]) if math.isfinite(float(ctm_weight[idx])) else math.nan,
                "ctm_weight_norm": float(ctm_weight_norm[idx]) if math.isfinite(float(ctm_weight_norm[idx])) else math.nan,
                "quality_score": float(quality_score[idx]),
                "quality_rank": int(ranks[idx]),
            }
        )
    summary = {
        "num_bits": int(num_bits),
        "num_train_samples": int(train.num_samples),
        "num_test_samples": int(test.num_samples) if test is not None else 0,
        "num_genuine_pairs_used": int(genuine_pairs),
        "num_impostor_pairs_used": int(impostor_pairs),
        "genuine_pairs_sampled": bool(genuine_sampled),
        "pair_sampling_seed": int(seed),
        "quality_score_mean": float(np.nanmean(quality_score)),
        "quality_score_std": float(np.nanstd(quality_score)),
        "quality_score_min": float(np.nanmin(quality_score)),
        "quality_score_max": float(np.nanmax(quality_score)),
        "top_quality_bits_preview": [int(i) for i in order[:20].tolist()],
        "missing_quality_components": missing_components,
    }
    write_csv(ROOT / "results" / "bit_quality_table.csv", rows)
    write_json(ROOT / "results" / "bit_quality_summary.json", summary)
    return rows, summary
