from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .eval_metrics import roc_eer_auc, summarize_scores
from .pair_protocol import EmbeddingSet


def _seed(master_key: str, user_id: str, version_id: str, block_id: int, purpose: str) -> int:
    payload = f"{master_key}|{user_id}|{version_id}|{block_id}|{purpose}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False) % (2**32)


def block_subkey_material(master_key: str, user_id: str, version_id: str, block_id: int, block_bits: int = 64, select_bits: int = 32) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(_seed(master_key, user_id, version_id, block_id, "perm"))
    perm = rng.permutation(block_bits).astype(np.int64)
    rng_sel = np.random.default_rng(_seed(master_key, user_id, version_id, block_id, "select"))
    selected = np.sort(rng_sel.choice(np.arange(block_bits), size=int(select_bits), replace=False)).astype(np.int64)
    rng_xor = np.random.default_rng(_seed(master_key, user_id, version_id, block_id, "xor"))
    xor_pm1 = np.where(rng_xor.integers(0, 2, size=block_bits) > 0, 1, -1).astype(np.int8)
    return {"perm": perm, "selected": selected, "xor_pm1": xor_pm1}


def protect_block_template(
    block_code: np.ndarray,
    master_key: str,
    user_id: str,
    version_id: str,
    select_bits: int = 32,
    use_xor: bool = True,
) -> tuple[np.ndarray, list[np.ndarray]]:
    blocks = np.asarray(block_code, dtype=np.int8)
    if blocks.ndim == 1:
        blocks = blocks.reshape(16, 64)
    out: list[np.ndarray] = []
    per_block: list[np.ndarray] = []
    for block in range(blocks.shape[0]):
        material = block_subkey_material(master_key, str(user_id), str(version_id), block, blocks.shape[1], select_bits)
        permuted = blocks[block][material["perm"]]
        if use_xor:
            permuted = (permuted * material["xor_pm1"]).astype(np.int8)
        selected = permuted[material["selected"]].astype(np.int8)
        out.append(selected)
        per_block.append(selected)
    return np.concatenate(out).astype(np.int8), per_block


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.asarray(a) != np.asarray(b)))


def protected_distance_for_pairs(
    source: EmbeddingSet,
    pairs: dict[str, Any],
    master_key: str,
    version_left: str,
    version_right: str,
    select_bits: int = 32,
    right_key_mode: str = "claimed_user",
) -> tuple[np.ndarray, np.ndarray]:
    blocks = source.hard_pm1.reshape(source.num_samples, 16, 64)
    left = np.asarray(pairs["genuine_left"], dtype=np.int64)
    right = np.asarray(pairs["genuine_right"], dtype=np.int64)
    imp_left = np.asarray(pairs["impostor_left"], dtype=np.int64)
    imp_right = np.asarray(pairs["impostor_right"], dtype=np.int64)

    def one_pair(li: int, ri: int, v_l: str, v_r: str, mode: str) -> float:
        claimed = str(source.user_ids[li])
        right_user = str(source.user_ids[ri]) if mode == "own_user" else claimed
        left_t, _ = protect_block_template(blocks[li], master_key, claimed, v_l, select_bits)
        right_t, _ = protect_block_template(blocks[ri], master_key, right_user, v_r, select_bits)
        return _dist(left_t, right_t)

    genuine = np.asarray([one_pair(int(l), int(r), version_left, version_right, right_key_mode) for l, r in zip(left, right)], dtype=np.float32)
    impostor = np.asarray([one_pair(int(l), int(r), version_left, version_right, right_key_mode) for l, r in zip(imp_left, imp_right)], dtype=np.float32)
    return genuine, impostor


def per_block_revocation_distance(source: EmbeddingSet, pairs: dict[str, Any], master_key: str, select_bits: int = 32) -> np.ndarray:
    blocks = source.hard_pm1.reshape(source.num_samples, 16, 64)
    left = np.asarray(pairs["genuine_left"], dtype=np.int64)
    right = np.asarray(pairs["genuine_right"], dtype=np.int64)
    per_block: list[list[float]] = [[] for _ in range(16)]
    for l, r in zip(left.tolist(), right.tolist()):
        user = str(source.user_ids[l])
        _, left_blocks = protect_block_template(blocks[l], master_key, user, "v1", select_bits)
        _, right_blocks = protect_block_template(blocks[r], master_key, user, "v2", select_bits)
        for block in range(16):
            per_block[block].append(_dist(left_blocks[block], right_blocks[block]))
    return np.asarray([np.mean(x) if x else np.nan for x in per_block], dtype=np.float32)


def evaluate_subkey_security(source: EmbeddingSet, pairs: dict[str, Any], master_key: str, select_bits: int = 32) -> dict[str, Any]:
    same_g, same_i = protected_distance_for_pairs(source, pairs, master_key, "v1", "v1", select_bits, "claimed_user")
    unknown_g = same_g
    _, unknown_attack = protected_distance_for_pairs(source, pairs, master_key + "::unknown", "v1", "unknown", select_bits, "own_user")
    rev_g, _ = protected_distance_for_pairs(source, pairs, master_key, "v1", "v2", select_bits, "claimed_user")
    cross_g, cross_i = protected_distance_for_pairs(source, pairs, master_key, "v1", "v2", select_bits, "claimed_user")
    per_block = per_block_revocation_distance(source, pairs, master_key, select_bits)
    same_stats = summarize_scores(same_g, same_i)
    unknown = roc_eer_auc(unknown_g, unknown_attack)
    revocation = float(np.mean(rev_g) - np.mean(same_g))
    return {
        "same_genuine": same_g,
        "same_impostor": same_i,
        "unknown_attack": unknown_attack,
        "revocation_genuine": rev_g,
        "cross_version_impostor": cross_i,
        "per_block_revocation": per_block,
        "same_stats": same_stats,
        "unknown_key_eer": float(unknown["eer"]),
        "unknown_key_auc": float(unknown["auc"]),
        "revocation": revocation,
        "revocation_unlinkability": revocation,
        "cross_version_distance": float(np.mean(cross_g)),
        "block_revocation_mean": float(np.nanmean(per_block)),
        "block_revocation_min": float(np.nanmin(per_block)),
    }

