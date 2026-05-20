from __future__ import annotations

import math
from typing import Any

import numpy as np

from .eval_metrics import minmax, normalized_hamming_for_pairs, rank_percentile, summarize_scores
from .pair_protocol import EmbeddingSet
from .reporting import stable_int_seed


def block_view(hard_pm1: np.ndarray, num_blocks: int = 16, block_bits: int = 64) -> np.ndarray:
    hard = np.asarray(hard_pm1, dtype=np.int8)
    return hard.reshape(hard.shape[0], int(num_blocks), int(block_bits))


def compute_block_bit_quality(source: EmbeddingSet, num_blocks: int = 16, block_bits: int = 64, impostor_sample_per_user: int = 512) -> dict[str, np.ndarray]:
    blocks = block_view(source.hard_pm1, num_blocks, block_bits)
    z_blocks = None if source.z is None else np.asarray(source.z, dtype=np.float32).reshape(source.num_samples, num_blocks, block_bits)
    genuine_mismatch = np.zeros((num_blocks, block_bits), dtype=np.float64)
    genuine_count = 0
    impostor_mismatch = np.zeros((num_blocks, block_bits), dtype=np.float64)
    impostor_count = 0
    rng = np.random.default_rng(20260520)
    users = sorted(source.grouped)
    for user in users:
        indices = source.grouped[user]
        enroll = int(indices[0])
        tail = np.asarray(indices[1:], dtype=np.int64)
        if tail.size:
            genuine_mismatch += np.sum(blocks[enroll][None, :, :] != blocks[tail], axis=0)
            genuine_count += int(tail.size)
        attacks = [np.asarray(source.grouped[other][1:], dtype=np.int64) for other in users if other != user]
        attack = np.concatenate(attacks) if attacks else np.asarray([], dtype=np.int64)
        if impostor_sample_per_user and attack.size > int(impostor_sample_per_user):
            attack = rng.choice(attack, size=int(impostor_sample_per_user), replace=False)
        if attack.size:
            impostor_mismatch += np.sum(blocks[enroll][None, :, :] != blocks[attack], axis=0)
            impostor_count += int(attack.size)
    genuine_flip = (genuine_mismatch / float(max(1, genuine_count))).astype(np.float32)
    impostor_flip = (impostor_mismatch / float(max(1, impostor_count))).astype(np.float32)
    stability = 1.0 - genuine_flip
    separation = np.maximum(impostor_flip - genuine_flip, 0.0)
    signed_mean = np.mean(blocks.astype(np.float32), axis=0)
    balance = np.clip(1.0 - np.abs(signed_mean), 0.0, 1.0).astype(np.float32)
    confidence = np.mean(np.abs(z_blocks), axis=0).astype(np.float32) if z_blocks is not None else np.ones_like(balance)
    q = (
        0.35 * rank_percentile(stability.reshape(-1)).reshape(num_blocks, block_bits)
        + 0.35 * rank_percentile(separation.reshape(-1)).reshape(num_blocks, block_bits)
        + 0.15 * rank_percentile(balance.reshape(-1)).reshape(num_blocks, block_bits)
        + 0.15 * rank_percentile(confidence.reshape(-1)).reshape(num_blocks, block_bits)
    ).astype(np.float32)
    return {
        "genuine_flip": genuine_flip,
        "impostor_flip": impostor_flip,
        "stability": stability.astype(np.float32),
        "separation": separation.astype(np.float32),
        "balance": balance.astype(np.float32),
        "confidence": confidence.astype(np.float32),
        "quality": q,
        "genuine_count": np.asarray([genuine_count], dtype=np.int64),
        "impostor_count": np.asarray([impostor_count], dtype=np.int64),
    }


def select_block_bits(
    quality: dict[str, np.ndarray],
    select_bits_per_block: int = 32,
    method: str = "stable-bit",
    seed: int = 20260520,
) -> list[np.ndarray]:
    selections: list[np.ndarray] = []
    q = np.asarray(quality["quality"], dtype=np.float32)
    stable = np.asarray(quality["stability"], dtype=np.float32)
    num_blocks, block_bits = q.shape
    rng = np.random.default_rng(int(seed))
    for block in range(num_blocks):
        if method == "random":
            local = np.sort(rng.choice(np.arange(block_bits), size=int(select_bits_per_block), replace=False))
        elif method in {"stable", "stable-bit", "reliability"}:
            scores = stable[block] if method in {"stable", "stable-bit"} else q[block]
            local = np.sort(np.argsort(-scores, kind="stable")[: int(select_bits_per_block)])
        else:
            raise ValueError(f"unknown block selection method: {method}")
        selections.append(local.astype(np.int64))
    return selections


def flatten_block_selections(selections: list[np.ndarray], block_bits: int = 64) -> np.ndarray:
    flat: list[int] = []
    for block, local in enumerate(selections):
        flat.extend((int(block) * int(block_bits) + np.asarray(local, dtype=np.int64)).tolist())
    return np.asarray(flat, dtype=np.int64)


def block_distance_matrix(source: EmbeddingSet, pairs: dict[str, Any], selections: list[np.ndarray], weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    hard_blocks = block_view(source.hard_pm1, len(selections), source.num_bits // len(selections))
    left_g = np.asarray(pairs["genuine_left"], dtype=np.int64)
    right_g = np.asarray(pairs["genuine_right"], dtype=np.int64)
    left_i = np.asarray(pairs["impostor_left"], dtype=np.int64)
    right_i = np.asarray(pairs["impostor_right"], dtype=np.int64)
    genuine_cols: list[np.ndarray] = []
    impostor_cols: list[np.ndarray] = []
    for block, local in enumerate(selections):
        local = np.asarray(local, dtype=np.int64)
        wg = None if weights is None else np.asarray(weights[block][local], dtype=np.float32)
        g_mismatch = hard_blocks[left_g, block][:, local] != hard_blocks[right_g, block][:, local]
        i_mismatch = hard_blocks[left_i, block][:, local] != hard_blocks[right_i, block][:, local]
        if wg is None:
            genuine_cols.append(g_mismatch.mean(axis=1).astype(np.float32))
            impostor_cols.append(i_mismatch.mean(axis=1).astype(np.float32))
        else:
            denom = float(np.sum(wg) + 1e-6)
            genuine_cols.append((g_mismatch.astype(np.float32) @ wg / denom).astype(np.float32))
            impostor_cols.append((i_mismatch.astype(np.float32) @ wg / denom).astype(np.float32))
    return np.stack(genuine_cols, axis=1), np.stack(impostor_cols, axis=1)


def evaluate_block_ctm(
    source: EmbeddingSet,
    pairs: dict[str, Any],
    quality: dict[str, np.ndarray],
    select_bits_per_block: int,
    method: str,
    seed: int = 20260520,
) -> dict[str, Any]:
    selections = select_block_bits(quality, select_bits_per_block, method, seed)
    weights = np.asarray(quality["quality"], dtype=np.float32) if method == "reliability" else None
    gm, im = block_distance_matrix(source, pairs, selections, weights)
    block_rows: list[dict[str, Any]] = []
    for block in range(gm.shape[1]):
        stats = summarize_scores(gm[:, block], im[:, block])
        block_rows.append(
            {
                "block_id": block,
                "selection_method": method,
                "block_selected_bits": int(len(selections[block])),
                "block_genuine_mean": stats["genuine_mean"],
                "block_impostor_mean": stats["impostor_mean"],
                "block_gap": stats["gap"],
                "block_eer": stats["eer"],
                "block_flip_rate": float(np.mean(quality["genuine_flip"][block])),
                "block_bit_balance": float(np.mean(quality["balance"][block])),
                "block_reliability_mean": float(np.mean(quality["quality"][block])),
            }
        )
    avg_g = gm.mean(axis=1)
    avg_i = im.mean(axis=1)
    flat = flatten_block_selections(selections)
    full_g = normalized_hamming_for_pairs(source.hard_pm1, pairs["genuine_left"], pairs["genuine_right"], flat)
    full_i = normalized_hamming_for_pairs(source.hard_pm1, pairs["impostor_left"], pairs["impostor_right"], flat)
    return {
        "selections": selections,
        "flat_indices": flat,
        "genuine_matrix": gm,
        "impostor_matrix": im,
        "block_rows": block_rows,
        "block_average": summarize_scores(avg_g, avg_i),
        "flat_selected": summarize_scores(full_g, full_i),
        "avg_genuine_scores": avg_g,
        "avg_impostor_scores": avg_i,
    }


def block_error_overlap(genuine_matrix: np.ndarray, impostor_matrix: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = genuine_matrix.shape[1]
    masks = []
    for block in range(n):
        stats = summarize_scores(genuine_matrix[:, block], impostor_matrix[:, block])
        fr = genuine_matrix[:, block] > float(stats["threshold"])
        fa = impostor_matrix[:, block] <= float(stats["threshold"])
        masks.append((fr, fa))
    for a in range(n):
        for b in range(a + 1, n):
            fr_a, fa_a = masks[a]
            fr_b, fa_b = masks[b]
            fa_union = np.sum(fa_a | fa_b)
            fr_union = np.sum(fr_a | fr_b)
            rows.append(
                {
                    "block_a": a,
                    "block_b": b,
                    "FA_jaccard": float(np.sum(fa_a & fa_b) / max(1, fa_union)),
                    "FR_jaccard": float(np.sum(fr_a & fr_b) / max(1, fr_union)),
                    "FA_overlap_count": int(np.sum(fa_a & fa_b)),
                    "FR_overlap_count": int(np.sum(fr_a & fr_b)),
                }
            )
    return rows

