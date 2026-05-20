from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from evaluate_ctm_aware_v3_security import evaluate_ctm_aware_security
from load_ctm_aware_v3_resources import RESULTS_DIR, SCORE_RECORDS_DIR, get_metric_utils, parse_float, write_csv, write_json
from selected_bit_ctm_aware_utils import (
    entropy_from_probability,
    global_metric_bundle,
    selected_indices_from_available_sources,
    selected_metric_bundle,
    weighted_mean,
)


def _sample_keys(split: Any) -> list[str]:
    user_ids = split.user_ids if split.user_ids is not None else np.asarray(["" for _ in range(split.num_samples)], dtype=object)
    paths = split.paths if split.paths is not None else np.asarray(["" for _ in range(split.num_samples)], dtype=object)
    order_ids = split.order_ids if split.order_ids is not None else np.arange(split.num_samples, dtype=np.int64)
    keys: list[str] = []
    for idx in range(split.num_samples):
        basename = Path(str(paths[idx])).name if str(paths[idx]) else ""
        keys.append(f"{str(user_ids[idx])}::{int(order_ids[idx])}::{basename}")
    return keys


def align_embeddings(current_split: Any, baseline_split: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    current_keys = _sample_keys(current_split)
    baseline_keys = _sample_keys(baseline_split)
    current_map = {key: idx for idx, key in enumerate(current_keys)}
    current_indices: list[int] = []
    baseline_indices: list[int] = []
    matched: list[str] = []
    for base_idx, key in enumerate(baseline_keys):
        cur_idx = current_map.get(key)
        if cur_idx is not None:
            baseline_indices.append(base_idx)
            current_indices.append(cur_idx)
            matched.append(key)
    if not matched:
        raise ValueError("no matched samples for drift")
    current = np.asarray(current_split.embeddings, dtype=np.float32)[current_indices]
    baseline = np.asarray(baseline_split.embeddings, dtype=np.float32)[baseline_indices]
    return current, baseline, matched


def compute_drift_metrics(group_name: str, checkpoint_tag: str, split_name: str, current_split: Any, baseline_split: Any, selected_weights: np.ndarray | None) -> dict[str, Any]:
    metric_utils = get_metric_utils()
    current, baseline, matched = align_embeddings(current_split, baseline_split)
    current_bits = metric_utils.hard_sign_binary(current)
    baseline_bits = metric_utils.hard_sign_binary(baseline)
    cosine = np.sum(current * baseline, axis=1) / (np.linalg.norm(current, axis=1) * np.linalg.norm(baseline, axis=1) + 1e-8)
    bit_mismatch = current_bits != baseline_bits
    mask_010 = np.abs(baseline) >= 0.10
    mask_020 = np.abs(baseline) >= 0.20
    per_bit_flip = np.mean(bit_mismatch, axis=0, dtype=np.float64)
    return {
        "group_name": str(group_name),
        "checkpoint_tag": str(checkpoint_tag),
        "split": str(split_name),
        "num_matched_samples": int(len(matched)),
        "z_mse_vs_R0": float(np.mean((current - baseline) ** 2)),
        "z_mae_vs_R0": float(np.mean(np.abs(current - baseline))),
        "z_cosine_mean_vs_R0": float(np.mean(cosine)),
        "z_norm_ratio_vs_R0": float(np.mean(np.linalg.norm(current, axis=1)) / (np.mean(np.linalg.norm(baseline, axis=1)) + 1e-8)),
        "abs_z_mean_ratio_vs_R0": float(np.mean(np.abs(current)) / (np.mean(np.abs(baseline)) + 1e-8)),
        "z_std_ratio_vs_R0": float(np.std(current) / (np.std(baseline) + 1e-8)),
        "bit_flip_vs_R0": float(np.mean(bit_mismatch)),
        "high_conf_bit_flip_010": float(np.mean(bit_mismatch[mask_010])) if np.any(mask_010) else 0.0,
        "high_conf_bit_flip_020": float(np.mean(bit_mismatch[mask_020])) if np.any(mask_020) else 0.0,
        "selected_bit_drift": weighted_mean(per_bit_flip, selected_weights) if selected_weights is not None else math.nan,
    }


def _near_zero_bundle(embeddings: np.ndarray, selected_weights: np.ndarray | None) -> dict[str, float]:
    abs_z = np.abs(np.asarray(embeddings, dtype=np.float32))
    out: dict[str, float] = {"abs_z_mean": float(np.mean(abs_z))}
    for suffix, threshold in (("001", 0.01), ("005", 0.05), ("010", 0.10), ("020", 0.20)):
        per_bit = np.mean(abs_z < float(threshold), axis=0, dtype=np.float64)
        out[f"near_zero_ratio_{suffix}"] = float(np.mean(per_bit))
        out[f"selected_bit_near_zero_ratio_{suffix}"] = weighted_mean(per_bit, selected_weights) if selected_weights is not None else math.nan
    return out


def _guardrail_decision(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    guard = config["guardrails"]
    reasons: list[str] = []

    def finite(value: Any) -> bool:
        return not math.isnan(parse_float(value))

    unknown_ok = finite(row.get("unknown_key_eer")) and float(row["unknown_key_eer"]) <= float(guard["unknown_guardrail"])
    revocation_ok = finite(row.get("revocation")) and float(row["revocation"]) >= float(guard["revocation_guardrail"])
    bit_flip_ok = finite(row.get("bit_flip_vs_R0")) and float(row["bit_flip_vs_R0"]) <= float(guard["bit_flip_guardrail"])
    if not unknown_ok:
        reasons.append("unknown_key_eer_guardrail_failed_or_missing")
    if not revocation_ok:
        reasons.append("revocation_guardrail_failed_or_missing")
    if not bit_flip_ok:
        reasons.append("bit_flip_guardrail_failed_or_missing")
    safe = bool(unknown_ok and revocation_ok and bit_flip_ok)

    deploy_checks = {
        "frozen_ctm_stolen_key_eer": float(guard["main_ctm_stolen_key_eer"]),
        "full1024_gate_eer": float(guard["raw_full1024_gate_eer"]),
        "allpairs_eer": float(guard["raw_allpairs_eer"]),
        "overlap_proxy": float(guard["raw_overlap_proxy"]),
    }
    deploy = safe
    for key, limit in deploy_checks.items():
        value = parse_float(row.get(key))
        ok = (not math.isnan(value)) and value <= limit
        deploy = deploy and ok
        if not ok:
            reasons.append(f"{key}_deploy_guardrail_failed_or_missing")

    return {
        "safe_feasible": bool(safe),
        "deploy_feasible": bool(deploy),
        "guardrail_failed_reasons": ";".join(reasons),
        "unknown_key_pass": bool(unknown_ok),
        "revocation_pass": bool(revocation_ok),
        "bit_flip_pass": bool(bit_flip_ok),
        "full1024_gate_pass": bool(parse_float(row.get("full1024_gate_eer")) <= float(guard["raw_full1024_gate_eer"])),
        "allpairs_pass": bool(parse_float(row.get("allpairs_eer")) <= float(guard["raw_allpairs_eer"])),
        "overlap_pass": bool(parse_float(row.get("overlap_proxy")) <= float(guard["raw_overlap_proxy"])),
        "frozen_ctm_pass": bool(parse_float(row.get("frozen_ctm_stolen_key_eer")) <= float(guard["main_ctm_stolen_key_eer"])),
    }


def assign_bqct_role(row: dict[str, Any], r0_row: dict[str, Any], config: dict[str, Any]) -> str:
    guard = config["guardrails"]
    if parse_float(row.get("unknown_key_eer")) > float(guard["unknown_guardrail"]) or parse_float(row.get("revocation")) < float(guard["revocation_guardrail"]):
        return "security_failed"
    if parse_float(row.get("bit_flip_vs_R0")) > float(guard["bit_flip_guardrail"]) or parse_float(row.get("high_conf_bit_flip_020")) > 0.005:
        return "unstable"
    selected_gap_improved = parse_float(row.get("selected_bit_quality_gap")) > parse_float(r0_row.get("selected_bit_quality_gap"))
    weighted_gap_improved = parse_float(row.get("weighted_hamming_gap")) > parse_float(r0_row.get("weighted_hamming_gap"))
    gate_repaired = parse_float(row.get("full1024_gate_eer")) <= float(guard["raw_full1024_gate_eer"])
    allpairs_repaired = parse_float(row.get("allpairs_eer")) <= float(guard["raw_allpairs_eer"])
    overlap_repaired = parse_float(row.get("overlap_proxy")) <= float(guard["raw_overlap_proxy"])
    raw_repaired = bool(gate_repaired and allpairs_repaired and overlap_repaired)
    repair_progress = parse_float(row.get("distance_to_deploy_guardrail")) < _v2_distance_to_deploy(guard)
    if (
        bool(row.get("deploy_feasible"))
        and parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(guard["v3_margin_best_ctm_eer"]) - 1e-12
        and weighted_gap_improved
        and selected_gap_improved
    ):
        return "ctm_aware_v3_strong_candidate"
    if bool(row.get("deploy_feasible")) and weighted_gap_improved and selected_gap_improved and parse_float(row.get("frozen_ctm_stolen_key_eer")) <= float(guard["main_ctm_stolen_key_eer"]):
        return "deploy_hardtail_repaired_candidate"
    if bool(row.get("deploy_feasible")) and weighted_gap_improved:
        return "deploy_tie_guardrail_repaired"
    if bool(row.get("deploy_feasible")) and raw_repaired:
        return "preserve_too_strong_loss_of_ctm_gain"
    if bool(row.get("safe_feasible")) and weighted_gap_improved and selected_gap_improved and repair_progress:
        return "safe_guardrail_repair_progress"
    if str(row.get("group_name")) == "G7_v2_best_recheck_no_preserve" and weighted_gap_improved and not bool(row.get("deploy_feasible")):
        return "no_preserve_tradeoff_confirmed"
    if weighted_gap_improved or selected_gap_improved:
        return "ctm_compatibility_retained_but_guardrail_failed"
    if raw_repaired and not (weighted_gap_improved and selected_gap_improved):
        return "preserve_too_strong_loss_of_ctm_gain"
    return "not_candidate"


def _positive_overshoot(value: Any, limit: float) -> float:
    parsed = parse_float(value)
    if math.isnan(parsed):
        return math.inf
    return max(0.0, parsed - float(limit))


def _v2_distance_to_deploy(guard: dict[str, Any]) -> float:
    return (
        _positive_overshoot(guard.get("ctm_aware_v2_best_gate_eer"), float(guard["raw_full1024_gate_eer"]))
        + _positive_overshoot(guard.get("ctm_aware_v2_best_allpairs_eer"), float(guard["raw_allpairs_eer"]))
        + _positive_overshoot(guard.get("ctm_aware_v2_best_overlap_proxy"), float(guard["raw_overlap_proxy"]))
    )


def add_guardrail_distances(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    guard = config["guardrails"]
    gate = parse_float(row.get("full1024_gate_eer")) - float(guard["raw_full1024_gate_eer"])
    allpairs = parse_float(row.get("allpairs_eer")) - float(guard["raw_allpairs_eer"])
    overlap = parse_float(row.get("overlap_proxy")) - float(guard["raw_overlap_proxy"])
    row["distance_to_gate_guardrail"] = gate
    row["distance_to_allpairs_guardrail"] = allpairs
    row["distance_to_overlap_guardrail"] = overlap
    row["distance_to_deploy_guardrail"] = max(0.0, gate) + max(0.0, allpairs) + max(0.0, overlap)
    row["v2_distance_to_deploy_guardrail"] = _v2_distance_to_deploy(guard)
    return row


def evaluate_embedding_checkpoint(
    *,
    group_name: str,
    checkpoint_tag: str,
    train_embedding_path: str | Path,
    test_embedding_path: str | Path,
    config: dict[str, Any],
    baseline_train_split: Any | None,
    baseline_test_split: Any | None,
    r0_row: dict[str, Any] | None,
    frozen_reliability: np.ndarray | None,
    frozen_pack_cache: dict[str, Any] | None,
    selected_frequency: np.ndarray | None,
    checkpoint_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metric_utils = get_metric_utils()
    train_split = metric_utils.load_embedding_npz(train_embedding_path, "train")
    test_split = metric_utils.load_embedding_npz(test_embedding_path, "test")
    if train_split.embeddings is None or test_split.embeddings is None:
        raise ValueError(f"failed to load embeddings for {group_name}/{checkpoint_tag}")

    train_bits = metric_utils.hard_sign_binary(train_split.embeddings)
    test_bits = metric_utils.hard_sign_binary(test_split.embeddings)
    gate_metrics, _, _ = metric_utils.evaluate_pair_pack(test_bits, metric_utils.build_frozen_eval_pairs(test_split))
    allpairs_metrics, _, _ = metric_utils.evaluate_pair_pack(test_bits, metric_utils.build_all_pairs(test_split))
    _, train_arrays, _ = metric_utils.compute_exact_per_bit_quality("train", train_split.embeddings, train_bits, train_split)
    _, test_arrays, _ = metric_utils.compute_exact_per_bit_quality("test", test_split.embeddings, test_bits, test_split)

    security = evaluate_ctm_aware_security(
        train_arrays=train_arrays,
        test_split=test_split,
        test_bits=test_bits,
        test_embeddings=np.asarray(test_split.embeddings, dtype=np.float32),
        config=config,
        frozen_reliability=frozen_reliability,
        frozen_pack_cache=frozen_pack_cache,
    )
    selected_weights = selected_frequency if selected_frequency is not None else security["selected_frequency"]
    if selected_weights is not None and float(np.sum(selected_weights)) <= 0:
        selected_weights = None

    global_train = global_metric_bundle(train_arrays)
    global_test = global_metric_bundle(test_arrays)
    selected_train = selected_metric_bundle(train_arrays, selected_weights)
    near_zero_test = _near_zero_bundle(np.asarray(test_split.embeddings, dtype=np.float32), selected_weights)
    near_zero_train = _near_zero_bundle(np.asarray(train_split.embeddings, dtype=np.float32), selected_weights)

    if baseline_train_split is None:
        baseline_train_split = train_split
    if baseline_test_split is None:
        baseline_test_split = test_split
    train_drift = compute_drift_metrics(group_name, checkpoint_tag, "train", train_split, baseline_train_split, selected_weights)
    test_drift = compute_drift_metrics(group_name, checkpoint_tag, "test", test_split, baseline_test_split, selected_weights)

    entropy = entropy_from_probability(np.mean(test_bits, axis=0, dtype=np.float64))
    meta = checkpoint_meta or {}
    row: dict[str, Any] = {
        "group_name": str(group_name),
        "checkpoint_tag": str(checkpoint_tag),
        "seed": meta.get("seed", ""),
        "batch_idx": meta.get("batch_idx", 0),
        "checkpoint_path": meta.get("checkpoint_path", ""),
        "loss_config": meta.get("loss_config", ""),
        "lr": meta.get("lr", ""),
        "lambda_g": meta.get("lambda_g", ""),
        "lambda_i": meta.get("lambda_i", ""),
        "lambda_tail": meta.get("lambda_tail", meta.get("lambda_gap", "")),
        "lambda_margin": meta.get("lambda_margin", ""),
        "lambda_preserve": meta.get("lambda_preserve", ""),
        "lambda_selected_preserve": meta.get("lambda_selected_preserve", ""),
        "m_imp": meta.get("m_imp", ""),
        "m_gap": meta.get("m_gap", ""),
        "margin": meta.get("margin", ""),
        "topK_genuine": meta.get("topK_genuine", ""),
        "topK_impostor": meta.get("topK_impostor", ""),
        "loss_total": meta.get("loss_total", ""),
        "loss_original": meta.get("loss_original", ""),
        "loss_cls": meta.get("loss_cls", ""),
        "loss_quant": meta.get("loss_quant", ""),
        "loss_balance": meta.get("loss_balance", ""),
        "loss_hard_genuine": meta.get("loss_hard_genuine", ""),
        "loss_hard_impostor": meta.get("loss_hard_impostor", ""),
        "loss_tail_gap": meta.get("loss_tail_gap", ""),
        "loss_prebinary_margin": meta.get("loss_prebinary_margin", ""),
        "loss_preserve": meta.get("loss_preserve", ""),
        "loss_selected_preserve": meta.get("loss_selected_preserve", ""),
        "hard_genuine_mean": meta.get("hard_genuine_mean", ""),
        "hard_impostor_mean": meta.get("hard_impostor_mean", ""),
        "genuine_p90": meta.get("genuine_p90", ""),
        "impostor_p10": meta.get("impostor_p10", ""),
        "tail_gap": meta.get("tail_gap", ""),
        "mean_gap": meta.get("mean_gap", ""),
        "num_genuine_pairs": meta.get("num_genuine_pairs", ""),
        "num_impostor_pairs": meta.get("num_impostor_pairs", ""),
        "num_hard_genuine": meta.get("num_hard_genuine", ""),
        "num_hard_impostor": meta.get("num_hard_impostor", ""),
        "pair_loss_active": meta.get("pair_loss_active", ""),
        "num_high_conf_bits": meta.get("num_high_conf_bits", ""),
        "num_selected_high_conf_bits": meta.get("num_selected_high_conf_bits", ""),
        "full1024_gate_eer": float(gate_metrics["eer"]),
        "allpairs_eer": float(allpairs_metrics["eer"]),
        "genuine_mean": float(allpairs_metrics["genuine_mean"]),
        "impostor_mean": float(allpairs_metrics["impostor_mean"]),
        "genuine_p95": float(allpairs_metrics["genuine_p95"]),
        "impostor_p5": float(allpairs_metrics["impostor_p5"]),
        "overlap_proxy": float(allpairs_metrics["overlap_proxy"]),
        "auc": float(allpairs_metrics["auc"]),
        "z_cosine_mean_vs_R0": float(test_drift["z_cosine_mean_vs_R0"]),
        "bit_flip_vs_R0": float(test_drift["bit_flip_vs_R0"]),
        "high_conf_bit_flip_010": float(test_drift["high_conf_bit_flip_010"]),
        "high_conf_bit_flip_020": float(test_drift["high_conf_bit_flip_020"]),
        "selected_bit_drift": float(test_drift["selected_bit_drift"]),
        "near_zero_ratio_001": float(near_zero_test["near_zero_ratio_001"]),
        "near_zero_ratio_005": float(near_zero_test["near_zero_ratio_005"]),
        "near_zero_ratio_010": float(near_zero_test["near_zero_ratio_010"]),
        "near_zero_ratio_020": float(near_zero_test["near_zero_ratio_020"]),
        "abs_z_mean": float(near_zero_test["abs_z_mean"]),
        "selected_bit_near_zero_ratio_010": float(near_zero_train["selected_bit_near_zero_ratio_010"]),
        "bit_balance_deviation_mean": float(global_test["balance_deviation"]),
        "bit_entropy_mean": float(global_test["bit_entropy"]),
        "effective_bit_count": float(np.sum(entropy)),
        "selected_bit_genuine_distance": float(selected_train["genuine_flip_rate"]),
        "selected_bit_impostor_distance": float(selected_train["impostor_diff_rate"]),
        "selected_bit_genuine_flip": float(selected_train["genuine_flip_rate"]),
        "selected_bit_impostor_diff": float(selected_train["impostor_diff_rate"]),
        "selected_bit_quality_gap": float(selected_train["quality_gap"]),
        "weighted_hamming_genuine_mean": float(security["frozen"]["weighted_hamming_genuine_mean"]),
        "weighted_hamming_impostor_mean": float(security["frozen"]["weighted_hamming_impostor_mean"]),
        "weighted_hamming_gap": float(security["frozen"]["weighted_hamming_gap"]),
        "frozen_ctm_stolen_key_eer": float(security["frozen"]["frozen_ctm_stolen_key_eer"]),
        "recomputed_ctm_stolen_key_eer": float(security["recomputed"]["recomputed_ctm_stolen_key_eer"]),
        "unknown_key_eer": float(security["frozen"]["unknown_key_eer"]),
        "fixed_unknown_far": math.nan,
        "revocation": float(security["frozen"]["revocation"]),
        "global_train_quality_gap": float(global_train["quality_gap"]),
        "global_train_near_zero_ratio_010": float(global_train["near_zero_ratio_010"]),
        "eval_status": "ok",
        "notes": meta.get("notes", ""),
    }
    row.update(_guardrail_decision(row, config))
    add_guardrail_distances(row, config)
    role_ref = r0_row if r0_row is not None else row
    row["bqct_role"] = assign_bqct_role(row, role_ref, config)
    write_json(
        SCORE_RECORDS_DIR / f"{group_name}_{checkpoint_tag}_score_record.json",
        {
            "group_name": str(group_name),
            "checkpoint_tag": str(checkpoint_tag),
            "seed": row.get("seed", ""),
            "batch_idx": row.get("batch_idx", ""),
            "allpairs": {
                "genuine_mean": row["genuine_mean"],
                "impostor_mean": row["impostor_mean"],
                "genuine_p95": row["genuine_p95"],
                "impostor_p5": row["impostor_p5"],
                "overlap_proxy": row["overlap_proxy"],
                "eer": row["allpairs_eer"],
                "auc": row["auc"],
            },
            "frozen_security_seed_rows": security.get("frozen_seed_rows", []),
            "recomputed_security_seed_rows": security.get("recomputed_seed_rows", []),
            "aggregate_row": row,
        },
    )
    return {
        "row": row,
        "train_split": train_split,
        "test_split": test_split,
        "train_drift": train_drift,
        "test_drift": test_drift,
        "train_arrays": train_arrays,
        "test_arrays": test_arrays,
        "frozen_reliability": security["frozen_reliability"],
        "selected_frequency": security["selected_frequency"],
        "frozen_pack_cache": security["frozen_pack_cache"],
        "selected_source": selected_indices_from_available_sources(config, security["frozen_reliability"]),
    }


def failed_eval_row(entry: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "group_name": str(entry.get("group_name", "")),
        "checkpoint_tag": str(entry.get("checkpoint_tag", "")),
        "batch_idx": entry.get("batch_idx", ""),
        "checkpoint_path": str(entry.get("checkpoint_path", "")),
        "loss_config": entry.get("loss_config", ""),
        "eval_status": "eval_failed",
        "candidate_status": "eval_failed",
        "bqct_role": "not_candidate",
        "safe_feasible": False,
        "deploy_feasible": False,
        "guardrail_failed_reasons": "eval_failed",
        "notes": f"{type(exc).__name__}: {exc}",
    }


def write_bqct_eval_outputs(rows: list[dict[str, Any]], *, results_dir: str | Path = RESULTS_DIR) -> None:
    root = Path(results_dir)
    write_csv(root / "bqct_checkpoint_eval.csv", rows)
    write_csv(
        root / "near_zero_eval.csv",
        [
            {
                key: row.get(key)
                for key in [
                    "group_name",
                    "checkpoint_tag",
                    "batch_idx",
                    "near_zero_ratio_001",
                    "near_zero_ratio_005",
                    "near_zero_ratio_010",
                    "near_zero_ratio_020",
                    "selected_bit_near_zero_ratio_010",
                    "abs_z_mean",
                    "bit_flip_vs_R0",
                ]
            }
            for row in rows
        ],
    )
    write_csv(
        root / "selected_bit_pair_metrics.csv",
        [
            {
                key: row.get(key)
                for key in [
                    "group_name",
                    "checkpoint_tag",
                    "batch_idx",
                    "selected_bit_near_zero_ratio_010",
                    "selected_bit_genuine_distance",
                    "selected_bit_impostor_distance",
                    "selected_bit_genuine_flip",
                    "selected_bit_impostor_diff",
                    "selected_bit_quality_gap",
                    "weighted_hamming_genuine_mean",
                    "weighted_hamming_impostor_mean",
                    "weighted_hamming_gap",
                    "hard_genuine_mean",
                    "hard_impostor_mean",
                    "genuine_p90",
                    "impostor_p10",
                    "tail_gap",
                    "selected_bit_drift",
                ]
            }
            for row in rows
        ],
    )
    write_csv(
        root / "protected_security_eval.csv",
        [
            {
                key: row.get(key)
                for key in [
                    "group_name",
                    "checkpoint_tag",
                    "batch_idx",
                    "frozen_ctm_stolen_key_eer",
                    "recomputed_ctm_stolen_key_eer",
                    "unknown_key_eer",
                    "fixed_unknown_far",
                    "revocation",
                    "weighted_hamming_gap",
                ]
            }
            for row in rows
        ],
    )
    write_csv(
        root / "guardrail_eval.csv",
        [
            {
                key: row.get(key)
                for key in [
                    "group_name",
                    "checkpoint_tag",
                    "batch_idx",
                    "safe_feasible",
                    "deploy_feasible",
                    "bqct_role",
                    "unknown_key_pass",
                    "revocation_pass",
                    "bit_flip_pass",
                    "full1024_gate_pass",
                    "allpairs_pass",
                    "overlap_pass",
                    "frozen_ctm_pass",
                    "distance_to_gate_guardrail",
                    "distance_to_allpairs_guardrail",
                    "distance_to_overlap_guardrail",
                    "distance_to_deploy_guardrail",
                    "guardrail_failed_reasons",
                ]
            }
            for row in rows
        ],
    )
