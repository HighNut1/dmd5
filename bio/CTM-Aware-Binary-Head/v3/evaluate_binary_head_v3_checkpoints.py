from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ctm_mask_loader_v3 import global_metric_bundle, selected_metric_bundle, weighted_mean
from evaluate_binary_head_v3_security import evaluate_binary_head_v3_security
from load_binary_head_v3_resources import (
    BASELINE_TEST_NPZ,
    BASELINE_TRAIN_NPZ,
    RESULTS_DIR,
    get_metric_utils,
    parse_float,
    safe_corr,
    write_csv,
)
from reliability_targets_v3 import reliability_collapse_status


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
    if not matched and current_split.num_samples == baseline_split.num_samples:
        current_indices = list(range(current_split.num_samples))
        baseline_indices = list(range(baseline_split.num_samples))
        matched = [str(idx) for idx in current_indices]
    if not matched:
        raise ValueError("no matched samples for drift")
    current = np.asarray(current_split.embeddings, dtype=np.float32)[current_indices]
    baseline = np.asarray(baseline_split.embeddings, dtype=np.float32)[baseline_indices]
    return current, baseline, matched


def compute_drift_metrics(current_split: Any, baseline_split: Any, selected_weights: np.ndarray | None) -> dict[str, Any]:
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
        "num_matched_samples": int(len(matched)),
        "z_mse_vs_R0": float(np.mean((current - baseline) ** 2)),
        "z_mae_vs_R0": float(np.mean(np.abs(current - baseline))),
        "z_cosine_mean_vs_R0": float(np.mean(cosine)),
        "bit_flip_vs_R0": float(np.mean(bit_mismatch)),
        "high_conf_bit_flip_010": float(np.mean(bit_mismatch[mask_010])) if np.any(mask_010) else 0.0,
        "high_conf_bit_flip_020": float(np.mean(bit_mismatch[mask_020])) if np.any(mask_020) else 0.0,
        "selected_bit_drift": weighted_mean(per_bit_flip, selected_weights) if selected_weights is not None else math.nan,
    }


def _near_zero_bundle(embeddings: np.ndarray, selected_weights: np.ndarray | None) -> dict[str, float]:
    abs_z = np.abs(np.asarray(embeddings, dtype=np.float32))
    out: dict[str, float] = {"abs_z_shifted_mean": float(np.mean(abs_z))}
    for suffix, threshold in (("001", 0.01), ("005", 0.05), ("010", 0.10), ("020", 0.20)):
        per_bit = np.mean(abs_z < float(threshold), axis=0, dtype=np.float64)
        out[f"near_zero_ratio_{suffix}"] = float(np.mean(per_bit))
        out[f"selected_bit_near_zero_ratio_{suffix}"] = weighted_mean(per_bit, selected_weights) if selected_weights is not None else math.nan
    return out


def _weighted_pair_distances(bits: np.ndarray, pair_pack: dict[str, Any], weights: np.ndarray | None, *, batch_size: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    bit_arr = np.asarray(bits, dtype=np.uint8)
    if weights is None or np.asarray(weights).size != bit_arr.shape[1] or float(np.sum(weights)) <= 0.0:
        w = np.ones(bit_arr.shape[1], dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32)
    active = w > 0
    w_active = w[active]

    def compute(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.empty(int(a.shape[0]), dtype=np.float32)
        for start in range(0, int(a.shape[0]), int(batch_size)):
            end = min(int(a.shape[0]), start + int(batch_size))
            mismatch = bit_arr[a[start:end]][:, active] != bit_arr[b[start:end]][:, active]
            out[start:end] = np.sum(mismatch * w_active[None, :], axis=1) / (np.sum(w_active) + 1e-8)
        return out

    return compute(pair_pack["genuine"]["a"], pair_pack["genuine"]["b"]), compute(pair_pack["impostor"]["a"], pair_pack["impostor"]["b"])


def _binary_head_npz_metrics(train_path: str | Path, q_target: np.ndarray | None, ctm_weights: np.ndarray | None, selected_indices: np.ndarray | None) -> dict[str, Any]:
    selected = np.asarray(selected_indices if selected_indices is not None else [], dtype=np.int64)
    with np.load(train_path, allow_pickle=False) as data:
        embeddings = np.asarray(data["embeddings"], dtype=np.float64)
        if "tau" in data.files:
            tau = np.asarray(data["tau"], dtype=np.float64)
        else:
            dim = embeddings.shape[1]
            tau = np.zeros(dim, dtype=np.float64)
        if "reliability" in data.files:
            reliability_mean_per_bit = np.mean(np.asarray(data["reliability"], dtype=np.float64), axis=0)
        else:
            dim = embeddings.shape[1]
            reliability_mean_per_bit = np.asarray(q_target, dtype=np.float64) if q_target is not None and np.asarray(q_target).size == dim else np.full(dim, np.nan)
        delta_z = np.asarray(data["delta_z"], dtype=np.float64) if "delta_z" in data.files else np.zeros_like(embeddings)
        z_raw = np.asarray(data["z_raw"], dtype=np.float64) if "z_raw" in data.files else embeddings
        z_base = np.asarray(data["z_base"], dtype=np.float64) if "z_base" in data.files else z_raw
        alpha = np.asarray(data["alpha"], dtype=np.float64) if "alpha" in data.files else np.asarray([0.0], dtype=np.float64)
    selected = selected[(selected >= 0) & (selected < tau.size)]
    q = np.asarray(q_target, dtype=np.float64) if q_target is not None else np.full(reliability_mean_per_bit.shape, np.nan)
    ctm = np.asarray(ctm_weights, dtype=np.float64) if ctm_weights is not None and np.asarray(ctm_weights).size == reliability_mean_per_bit.size else np.full(reliability_mean_per_bit.shape, np.nan)
    tau_abs_mean = float(np.mean(np.abs(tau))) if tau.size else math.nan
    tau_abs_max = float(np.max(np.abs(tau))) if tau.size else math.nan
    z_shift = z_raw - z_base
    cosine = np.sum(z_raw * z_base, axis=1) / (np.linalg.norm(z_raw, axis=1) * np.linalg.norm(z_base, axis=1) + 1e-8)
    delta_z_abs_mean = float(np.mean(np.abs(delta_z))) if delta_z.size else math.nan
    z_cosine = float(np.mean(cosine)) if cosine.size else math.nan
    configured_delta_status = "ok"
    return {
        "delta_z_abs_mean": delta_z_abs_mean,
        "delta_z_abs_max": float(np.max(np.abs(delta_z))) if delta_z.size else math.nan,
        "z_shift_abs_mean": float(np.mean(np.abs(z_shift))) if z_shift.size else math.nan,
        "z_cosine_mean_vs_zbase": z_cosine,
        "alpha_mean": float(np.mean(alpha)) if alpha.size else math.nan,
        "alpha_abs_max": float(np.max(np.abs(alpha))) if alpha.size else math.nan,
        "tau_abs_mean": tau_abs_mean,
        "tau_abs_max": tau_abs_max,
        "tau_std": float(np.std(tau)) if tau.size else math.nan,
        "tau_selected_abs_mean": float(np.mean(np.abs(tau[selected]))) if selected.size else math.nan,
        "reliability_mean": float(np.nanmean(reliability_mean_per_bit)),
        "reliability_std": float(np.nanstd(reliability_mean_per_bit)),
        "reliability_selected_mean": float(np.nanmean(reliability_mean_per_bit[selected])) if selected.size else math.nan,
        "reliability_quality_corr": safe_corr(reliability_mean_per_bit, q),
        "reliability_ctm_weight_corr": safe_corr(reliability_mean_per_bit, ctm),
        "reliability_collapse_status": reliability_collapse_status(reliability_mean_per_bit),
        "tau_drift_status": "tau_near_limit" if tau_abs_max >= 0.0475 else "ok",
        "delta_drift_status": configured_delta_status if delta_z_abs_mean <= 0.01 and z_cosine >= 0.999 else "delta_drift",
    }


def _guardrail_decision(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    guard = config["guardrails"]
    reasons: list[str] = []

    def finite(value: Any) -> bool:
        return not math.isnan(parse_float(value))

    unknown_ok = finite(row.get("unknown_key_eer")) and parse_float(row.get("unknown_key_eer")) <= float(guard["unknown_guardrail"])
    revocation_ok = finite(row.get("revocation")) and parse_float(row.get("revocation")) >= float(guard["revocation_guardrail"])
    bit_flip_ok = finite(row.get("bit_flip_vs_R0")) and parse_float(row.get("bit_flip_vs_R0")) <= float(guard["bit_flip_guardrail"])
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
        "bit_flip_vs_R0": float(guard["bit_flip_guardrail"]),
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


def assign_bqct_role(row: dict[str, Any], config: dict[str, Any]) -> str:
    guard = config["guardrails"]
    if parse_float(row.get("unknown_key_eer")) > float(guard["unknown_guardrail"]) or parse_float(row.get("revocation")) < float(guard["revocation_guardrail"]):
        return "security_failed"
    if parse_float(row.get("bit_flip_vs_R0")) > float(guard["bit_flip_guardrail"]) or parse_float(row.get("high_conf_bit_flip_020")) > 0.005:
        return "unstable"
    if str(row.get("reliability_collapse_status")) != "ok":
        return "reliability_collapse"
    weighted_gap_improved = parse_float(row.get("weighted_hamming_gap")) > float(guard["r0_weighted_hamming_gap"])
    ctm_eer_improved = parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(guard["main_ctm_stolen_key_eer"])
    rel_weak = parse_float(row.get("lambda_rel")) <= 0.0001
    rel_corr = parse_float(row.get("reliability_quality_corr"))
    rel_ctm_finite = not math.isnan(parse_float(row.get("reliability_ctm_weight_corr")))
    near_zero_effective = parse_float(row.get("near_zero_ratio_010")) < 0.19082438151041667 or parse_float(row.get("selected_bit_near_zero_ratio_010")) < 0.05143232873987268
    if (
        bool(row.get("deploy_feasible"))
        and parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(guard["ctm_aware_v3_deploy_repair_ctm_eer"])
    ):
        return "strong_binary_head_candidate"
    if (
        bool(row.get("deploy_feasible"))
        and parse_float(row.get("frozen_ctm_stolen_key_eer")) <= float(guard["binary_head_v2_best_ctm_eer"])
    ):
        return "deploy_binary_head_candidate"
    if str(row.get("group_name")) == "G6_aggressive_diagnostic":
        return "structure_upper_bound_diagnostic"
    if rel_weak and rel_ctm_finite and (weighted_gap_improved or parse_float(row.get("recomputed_ctm_stolen_key_eer")) < parse_float(row.get("frozen_ctm_stolen_key_eer"))) and abs(rel_corr) < 0.999:
        return "reliability_new_ranking_candidate"
    if (
        near_zero_effective
        and parse_float(row.get("tau_abs_mean")) > 1e-8
        and bool(row.get("safe_feasible"))
        and bool(row.get("full1024_gate_pass"))
        and bool(row.get("allpairs_pass"))
        and bool(row.get("overlap_pass"))
        and parse_float(row.get("bit_flip_vs_R0")) <= float(guard["bit_flip_guardrail"])
    ):
        return "tau_effective_candidate"
    if (ctm_eer_improved or weighted_gap_improved) and not bool(row.get("deploy_feasible")):
        return "ctm_improved_guardrail_failed"
    return "not_candidate"


def add_guardrail_distances(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    guard = config["guardrails"]
    gate = parse_float(row.get("full1024_gate_eer")) - float(guard["raw_full1024_gate_eer"])
    allpairs = parse_float(row.get("allpairs_eer")) - float(guard["raw_allpairs_eer"])
    overlap = parse_float(row.get("overlap_proxy")) - float(guard["raw_overlap_proxy"])
    row["distance_to_gate_guardrail"] = gate
    row["distance_to_allpairs_guardrail"] = allpairs
    row["distance_to_overlap_guardrail"] = overlap
    row["distance_to_deploy_guardrail"] = max(0.0, gate) + max(0.0, allpairs) + max(0.0, overlap)
    return row


def _load_metadata_from_npz(path: str | Path) -> dict[str, Any]:
    try:
        with np.load(path, allow_pickle=False) as data:
            if "metadata" in data.files:
                value = str(np.asarray(data["metadata"]).item())
                return json.loads(value)
    except Exception:
        return {}
    return {}


def evaluate_embedding_checkpoint(
    *,
    group_name: str,
    checkpoint_tag: str,
    train_embedding_path: str | Path,
    test_embedding_path: str | Path,
    config: dict[str, Any],
    baseline_train_split: Any,
    baseline_test_split: Any,
    ctm_info: dict[str, Any],
    q_info: dict[str, Any],
    frozen_reliability: np.ndarray | None,
    frozen_pack_cache: dict[str, Any] | None,
    security_cache: dict[str, Any] | None = None,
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
    allpairs_pack = metric_utils.build_all_pairs(test_split)
    allpairs_metrics, _, _ = metric_utils.evaluate_pair_pack(test_bits, allpairs_pack)
    _, train_arrays, _ = metric_utils.compute_exact_per_bit_quality("train", train_split.embeddings, train_bits, train_split)
    _, test_arrays, _ = metric_utils.compute_exact_per_bit_quality("test", test_split.embeddings, test_bits, test_split)

    security_failed = False
    security_cache = security_cache if security_cache is not None else {}
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(train_bits).tobytes())
    digest.update(np.ascontiguousarray(test_bits).tobytes())
    digest.update(np.ascontiguousarray(np.round(np.abs(np.asarray(train_split.embeddings, dtype=np.float32)), 4)).tobytes())
    digest.update(np.ascontiguousarray(np.round(np.abs(np.asarray(test_split.embeddings, dtype=np.float32)), 4)).tobytes())
    security_key = digest.hexdigest()
    try:
        if security_key in security_cache:
            security = security_cache[security_key]
        else:
            security = evaluate_binary_head_v3_security(
                train_arrays=train_arrays,
                test_split=test_split,
                test_bits=test_bits,
                test_embeddings=np.asarray(test_split.embeddings, dtype=np.float32),
                config=config,
                frozen_reliability=frozen_reliability,
                frozen_pack_cache=frozen_pack_cache,
            )
            security_cache[security_key] = security
    except Exception as exc:
        security_failed = True
        security = {
            "frozen_reliability": frozen_reliability,
            "frozen_pack_cache": frozen_pack_cache,
            "selected_frequency": np.asarray(ctm_info.get("full_weights", []), dtype=np.float64),
            "frozen": {
                "frozen_ctm_stolen_key_eer": math.nan,
                "unknown_key_eer": math.nan,
                "revocation": math.nan,
                "weighted_hamming_genuine_mean": math.nan,
                "weighted_hamming_impostor_mean": math.nan,
                "weighted_hamming_gap": math.nan,
            },
            "recomputed": {"recomputed_ctm_stolen_key_eer": math.nan},
            "failure": f"{type(exc).__name__}: {exc}",
        }

    selected_weights = np.asarray(security.get("selected_frequency", []), dtype=np.float64)
    if selected_weights.size != int(train_bits.shape[1]) or float(np.sum(selected_weights)) <= 0:
        selected_weights = np.asarray(ctm_info.get("full_weights", []), dtype=np.float64)
    if selected_weights.size != int(train_bits.shape[1]) or float(np.sum(selected_weights)) <= 0:
        selected_weights = None

    global_test = global_metric_bundle(test_arrays)
    selected_train = selected_metric_bundle(train_arrays, selected_weights)
    near_zero_test = _near_zero_bundle(np.asarray(test_split.embeddings, dtype=np.float32), selected_weights)
    near_zero_train = _near_zero_bundle(np.asarray(train_split.embeddings, dtype=np.float32), selected_weights)
    test_drift = compute_drift_metrics(test_split, baseline_test_split, selected_weights)

    entropy = global_test["effective_bit_count"]
    meta = {**_load_metadata_from_npz(test_embedding_path), **(checkpoint_meta or {})}
    bh_metrics = _binary_head_npz_metrics(
        train_embedding_path,
        np.asarray(q_info.get("q_target", []), dtype=np.float32),
        np.asarray(ctm_info.get("full_weights", []), dtype=np.float32),
        np.asarray(ctm_info.get("selected_indices", []), dtype=np.int64),
    )
    selected_genuine_d, selected_impostor_d = _weighted_pair_distances(test_bits, allpairs_pack, selected_weights)
    percentile = lambda arr, value: math.nan if arr.size == 0 else float(np.percentile(arr, value))
    row: dict[str, Any] = {
        "group_name": str(group_name),
        "checkpoint_tag": str(checkpoint_tag),
        "batch_idx": meta.get("batch_idx", 0),
        "checkpoint_path": meta.get("checkpoint_path", ""),
        "loss_config": meta.get("loss_config", ""),
        "trainable_parts": meta.get("trainable_parts", ""),
        "hash_head_lr": meta.get("hash_head_lr", ""),
        "residual_adapter_lr": meta.get("residual_adapter_lr", ""),
        "alpha_lr": meta.get("alpha_lr", ""),
        "reliability_head_lr": meta.get("reliability_head_lr", ""),
        "tau_lr": meta.get("tau_lr", ""),
        "lambda_ctm": meta.get("lambda_ctm", ""),
        "lambda_rel": meta.get("lambda_rel", ""),
        "lambda_tau": meta.get("lambda_tau", ""),
        "lambda_delta": meta.get("lambda_delta", ""),
        "lambda_preserve": meta.get("lambda_preserve", ""),
        "lambda_selected_preserve": meta.get("lambda_selected_preserve", ""),
        "tau_max": meta.get("tau_max", config.get("model", {}).get("tau_max", 0.05)),
        "alpha_init": meta.get("alpha_init", config.get("model", {}).get("alpha_init", 0.03)),
        "use_z_base_anchor": meta.get("use_z_base_anchor", False),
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
        "abs_z_shifted_mean": float(near_zero_test["abs_z_shifted_mean"]),
        "selected_bit_near_zero_ratio_010": float(near_zero_train["selected_bit_near_zero_ratio_010"]),
        "bit_balance_deviation_mean": float(global_test["balance_deviation"]),
        "bit_entropy_mean": float(global_test["bit_entropy"]),
        "effective_bit_count": float(entropy),
        "selected_bit_genuine_distance": float(selected_train["genuine_flip_rate"]),
        "selected_bit_impostor_distance": float(selected_train["impostor_diff_rate"]),
        "selected_bit_quality_gap": float(selected_train["quality_gap"]),
        "weighted_hamming_genuine_mean": float(security["frozen"]["weighted_hamming_genuine_mean"]),
        "weighted_hamming_impostor_mean": float(security["frozen"]["weighted_hamming_impostor_mean"]),
        "weighted_hamming_gap": float(security["frozen"]["weighted_hamming_gap"]),
        "hard_genuine_mean": float(np.mean(selected_genuine_d)) if selected_genuine_d.size else math.nan,
        "hard_impostor_mean": float(np.mean(selected_impostor_d)) if selected_impostor_d.size else math.nan,
        "genuine_p90": percentile(selected_genuine_d, 90),
        "impostor_p10": percentile(selected_impostor_d, 10),
        "tail_gap": percentile(selected_impostor_d, 10) - percentile(selected_genuine_d, 90),
        "frozen_ctm_stolen_key_eer": float(security["frozen"]["frozen_ctm_stolen_key_eer"]),
        "recomputed_ctm_stolen_key_eer": float(security["recomputed"]["recomputed_ctm_stolen_key_eer"]),
        "unknown_key_eer": float(security["frozen"]["unknown_key_eer"]),
        "fixed_unknown_far": math.nan,
        "revocation": float(security["frozen"]["revocation"]),
        "eval_status": "security_partial" if security_failed else "ok",
        "notes": security.get("failure", ""),
        **bh_metrics,
    }
    row.update(_guardrail_decision(row, config))
    add_guardrail_distances(row, config)
    row["bqct_role"] = assign_bqct_role(row, config)
    if group_name == "G0_R0_Z0" and checkpoint_tag == "R0_reference":
        row["bqct_role"] = "r0_reference"
    row["candidate_status"] = "candidate" if row["bqct_role"] in {"strong_binary_head_candidate", "deploy_binary_head_candidate", "reliability_new_ranking_candidate", "tau_effective_candidate"} else "diagnostic_only"
    return {
        "row": row,
        "train_split": train_split,
        "test_split": test_split,
        "train_arrays": train_arrays,
        "test_arrays": test_arrays,
        "frozen_reliability": security.get("frozen_reliability"),
        "selected_frequency": security.get("selected_frequency"),
        "frozen_pack_cache": security.get("frozen_pack_cache"),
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


def evaluate_all_exports(
    *,
    exports: list[dict[str, Any]],
    config: dict[str, Any],
    ctm_info: dict[str, Any],
    q_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    baseline_train_split = get_metric_utils().load_embedding_npz(BASELINE_TRAIN_NPZ, "train")
    baseline_test_split = get_metric_utils().load_embedding_npz(BASELINE_TEST_NPZ, "test")
    eval_rows: list[dict[str, Any]] = []
    frozen_reliability = None
    frozen_pack_cache = None

    r0_entry = {
        "group_name": "G0_R0_Z0",
        "checkpoint_tag": "R0_reference",
        "train_embedding_path": str(BASELINE_TRAIN_NPZ),
        "test_embedding_path": str(BASELINE_TEST_NPZ),
        "metadata": {"batch_idx": 0, "loss_config": "R0_eval", "trainable_parts": "none"},
    }
    entries = [r0_entry] + exports
    context: dict[str, Any] = {}
    security_cache: dict[str, Any] = {}
    for idx, entry in enumerate(entries, start=1):
        print(f"[eval] {idx}/{len(entries)} {entry.get('group_name')} {entry.get('checkpoint_tag')}", flush=True)
        try:
            result = evaluate_embedding_checkpoint(
                group_name=str(entry["group_name"]),
                checkpoint_tag=str(entry["checkpoint_tag"]),
                train_embedding_path=entry["train_embedding_path"],
                test_embedding_path=entry["test_embedding_path"],
                config=config,
                baseline_train_split=baseline_train_split,
                baseline_test_split=baseline_test_split,
                ctm_info=ctm_info,
                q_info=q_info,
                frozen_reliability=frozen_reliability,
                frozen_pack_cache=frozen_pack_cache,
                security_cache=security_cache,
                checkpoint_meta=entry.get("metadata", {}),
            )
            row = result["row"]
            eval_rows.append(row)
            if frozen_reliability is None and result.get("frozen_reliability") is not None:
                frozen_reliability = result["frozen_reliability"]
            if frozen_pack_cache is None and result.get("frozen_pack_cache") is not None:
                frozen_pack_cache = result["frozen_pack_cache"]
            context = {
                "frozen_reliability": frozen_reliability,
                "frozen_pack_cache": frozen_pack_cache,
                "baseline_train_split": baseline_train_split,
                "baseline_test_split": baseline_test_split,
            }
        except Exception as exc:
            eval_rows.append(failed_eval_row(entry, exc))
    write_bqct_eval_outputs(eval_rows)
    return eval_rows, context
