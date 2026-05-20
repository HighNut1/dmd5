from __future__ import annotations

from typing import Any

import numpy as np

from auto_search_common import (
    ROOT,
    TRAIN_EMBEDDINGS,
    build_protocol_by_user,
    compare_distance_sets,
    load_embedding_source,
    load_profile_reliability,
    load_quality_table,
    minmax,
    score_seed,
    select_final_d4_bits,
    write_csv,
    write_json,
)


def _flatten_pairs(protocol: dict[str, Any], pair_kind: str, selected_indices: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    left: list[int] = []
    right: list[int] = []
    offset = 0
    selected_set = None if selected_indices is None else set(int(x) for x in selected_indices.tolist())
    for item in protocol["by_user"].values():
        probes = np.asarray(item[pair_kind], dtype=np.int64)
        for probe in probes.tolist():
            if selected_set is None or offset in selected_set:
                left.append(int(item["enroll"]))
                right.append(int(probe))
            offset += 1
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)


def _mismatch_rate(source, left: np.ndarray, right: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    if left.size == 0:
        return np.asarray(fallback, dtype=np.float64)
    diff_sum = np.zeros(source.dim, dtype=np.float64)
    batch = 4096
    for start in range(0, int(left.size), batch):
        end = min(start + batch, int(left.size))
        diff_sum += np.sum(source.binary[left[start:end]] != source.binary[right[start:end]], axis=0, dtype=np.float64)
    return diff_sum / float(left.size)


def _estimate_base_frequency(source, reliability: np.ndarray, seed_count: int = 5) -> np.ndarray:
    counts = np.zeros(source.dim, dtype=np.float64)
    total = 0
    for seed_index in range(int(seed_count)):
        key = f"chaotic_system_cui_3_v1_kc_nct_v1::ctm::stability_{seed_index:03d}::v1"
        for user_id in source.users:
            selected = select_final_d4_bits(user_id, key, source.dim, reliability, G=768)
            counts[selected] += 1.0
            total += 1
    return counts / float(max(1, total))


def implement_sec_qec_ctm() -> dict[str, Any]:
    reliability, rel_audit, rel_arrays = load_profile_reliability()
    quality = load_quality_table()
    train = load_embedding_source("train", TRAIN_EMBEDDINGS)
    protocol = build_protocol_by_user(train, impostor_sample_per_user=64, seed=20260517)

    base_outputs = [
        score_seed(train, protocol, seed_index=idx, seed_prefix="stability", reliability=reliability, include_security=False)
        for idx in range(5)
    ]
    base_g = np.mean(np.stack([x["base_genuine"] for x in base_outputs], axis=0), axis=0)
    base_i = np.mean(np.stack([x["base_impostor"] for x in base_outputs], axis=0), axis=0)
    base_stats = compare_distance_sets(base_g, base_i, negative_name="attack")
    threshold = float(base_stats["eer_threshold"])
    false_reject_idx = np.where(base_g > threshold)[0]
    false_accept_idx = np.where(base_i <= threshold)[0]
    hard_genuine_idx = np.where(base_g >= np.quantile(base_g, 0.90))[0]
    hard_impostor_idx = np.where(base_i <= np.quantile(base_i, 0.10))[0]

    g_left_fr, g_right_fr = _flatten_pairs(protocol, "genuine", false_reject_idx)
    i_left_fa, i_right_fa = _flatten_pairs(protocol, "impostor", false_accept_idx)
    g_left_hard, g_right_hard = _flatten_pairs(protocol, "genuine", hard_genuine_idx)
    i_left_hard, i_right_hard = _flatten_pairs(protocol, "impostor", hard_impostor_idx)

    fallback_genuine = np.asarray(rel_arrays["genuine_flip"], dtype=np.float64)
    fallback_impostor = np.asarray(rel_arrays["impostor_diff"], dtype=np.float64)
    fr_flip = _mismatch_rate(train, g_left_fr, g_right_fr, fallback_genuine)
    fa_diff = _mismatch_rate(train, i_left_fa, i_right_fa, fallback_impostor)
    hard_g_flip = _mismatch_rate(train, g_left_hard, g_right_hard, fallback_genuine)
    hard_i_diff = _mismatch_rate(train, i_left_hard, i_right_hard, fallback_impostor)

    if "quality_score" in quality:
        quality_score = np.asarray(quality["quality_score"], dtype=np.float64)
    else:
        quality_score = 0.45 * minmax(rel_arrays["stability"]) + 0.35 * minmax(rel_arrays["impostor_diff"]) + 0.20 * minmax(rel_arrays["confidence"])
    balance = np.asarray(quality.get("balance", rel_arrays["balance"]), dtype=np.float64)
    confidence = np.asarray(quality.get("confidence", rel_arrays["confidence"]), dtype=np.float64)
    near_zero = np.asarray(quality.get("near_zero_ratio", 1.0 - minmax(confidence)), dtype=np.float64)
    base_freq = _estimate_base_frequency(train, reliability, seed_count=5)

    quality_term = minmax(0.55 * minmax(quality_score) + 0.25 * minmax(balance) + 0.20 * minmax(confidence))
    error_pair_gain = minmax(0.55 * minmax(fa_diff) + 0.45 * minmax(1.0 - fr_flip))
    hard_impostor_separation = minmax(hard_i_diff)
    hard_genuine_stability = minmax(1.0 - hard_g_flip)
    union_new_bit_penalty = minmax(1.0 - base_freq)
    revocation_risk = minmax(0.6 * minmax(rel_arrays["genuine_flip"]) + 0.4 * minmax(near_zero))
    correction = (
        0.30 * quality_term
        + 0.25 * error_pair_gain
        + 0.20 * hard_impostor_separation
        + 0.15 * hard_genuine_stability
        - 0.10 * union_new_bit_penalty
        - 0.10 * revocation_risk
    )
    correction = minmax(correction)

    bit_rows = []
    for idx in range(train.dim):
        bit_rows.append(
            {
                "bit_idx": idx,
                "correction_score": float(correction[idx]),
                "quality_term": float(quality_term[idx]),
                "error_pair_gain": float(error_pair_gain[idx]),
                "hard_impostor_separation": float(hard_impostor_separation[idx]),
                "hard_genuine_stability": float(hard_genuine_stability[idx]),
                "union_new_bit_penalty": float(union_new_bit_penalty[idx]),
                "revocation_risk": float(revocation_risk[idx]),
                "base_frequency_estimate": float(base_freq[idx]),
            }
        )
    write_csv(ROOT / "candidates" / "sec_qec_bit_correction_scores.csv", bit_rows)

    candidate_configs: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for max_union in [0.65, 0.75, 0.85]:
        if max_union < 0.75:
            skipped.append({"max_union_coverage": max_union, "reason": "infeasible because exact base mask already uses 768/1024 bits"})
            continue
        for G_aux in [64, 128, 192, 256]:
            for pool_size in [256, 384, 512]:
                if max_union == 0.85 and G_aux == 64:
                    continue
                config_name = f"SEC_QEC_Gaux{G_aux}_pool{pool_size}_union{str(max_union).replace('.', 'p')}"
                pool_bits = np.argsort(-correction, kind="mergesort")[:pool_size].astype(int).tolist()
                candidate_configs.append(
                    {
                        "method_name": "SEC-QEC-CTM",
                        "config_name": config_name,
                        "G_base": 768,
                        "G_aux": int(G_aux),
                        "pool_size": int(pool_size),
                        "max_union_coverage": float(max_union),
                        "exclude_base_bits": False,
                        "eta_aux": 0.025,
                        "alpha_grid": "0.05|0.10|0.15|0.20|0.25",
                        "pool_bits": "|".join(str(x) for x in pool_bits),
                        "status": "implemented",
                    }
                )
    write_csv(ROOT / "results" / "candidate_config_table.csv", candidate_configs)
    write_json(
        ROOT / "candidates" / "sec_qec_implementation_summary.json",
        {
            "method_name": "SEC-QEC-CTM",
            "train_protocol": {
                "num_genuine_pairs": int(protocol["num_genuine"]),
                "num_impostor_pairs": int(protocol["num_impostor"]),
                "impostor_sample_per_user": 64,
                "base_seed_count_for_error_mining": 5,
            },
            "train_base_eer_for_error_mining": float(base_stats["eer"]),
            "train_base_threshold_for_error_mining": threshold,
            "false_reject_pairs": int(false_reject_idx.size),
            "false_accept_pairs": int(false_accept_idx.size),
            "hard_genuine_pairs": int(hard_genuine_idx.size),
            "hard_impostor_pairs": int(hard_impostor_idx.size),
            "num_candidate_configs": int(len(candidate_configs)),
            "skipped_configs": skipped,
            "reliability_audit": rel_audit,
        },
    )
    np.savez_compressed(ROOT / "cache" / "sec_qec_correction_score.npz", correction_score=correction.astype(np.float32))
    return {"num_candidate_configs": len(candidate_configs), "skipped_configs": skipped}


def main() -> None:
    implement_sec_qec_ctm()


if __name__ == "__main__":
    main()
