from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from load_margin_retrain_resources import get_d4_adapter, parse_float, read_csv_rows, read_json


def entropy_from_probability(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return -(clipped * np.log2(clipped) + (1.0 - clipped) * np.log2(1.0 - clipped))


def weighted_mean(values: np.ndarray, weights: np.ndarray | None) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if weights is None:
        return float(np.nanmean(arr)) if arr.size else math.nan
    w = np.asarray(weights, dtype=np.float64)
    if arr.size == 0 or w.size == 0 or float(np.nansum(w)) <= 0.0:
        return math.nan
    return float(np.nansum(arr * w) / np.nansum(w))


def global_metric_bundle(metric_arrays: dict[str, np.ndarray]) -> dict[str, float]:
    entropy = entropy_from_probability(metric_arrays["bit_mean"])
    return {
        "genuine_flip_rate": float(np.nanmean(metric_arrays["genuine_flip_rate"])),
        "impostor_diff_rate": float(np.nanmean(metric_arrays["impostor_diff_rate"])),
        "quality_gap": float(np.nanmean(metric_arrays["quality_gap"])),
        "near_zero_ratio_010": float(np.nanmean(metric_arrays["near_zero_ratio_010"])),
        "abs_confidence_mean": float(np.nanmean(metric_arrays["abs_confidence_mean"])),
        "balance_deviation": float(np.nanmean(np.abs(metric_arrays["bit_mean"] - 0.5))),
        "bit_entropy": float(np.nanmean(entropy)),
        "effective_bit_count": float(np.nansum(entropy)),
    }


def selected_metric_bundle(metric_arrays: dict[str, np.ndarray], weights: np.ndarray | None) -> dict[str, float]:
    entropy = entropy_from_probability(metric_arrays["bit_mean"])
    return {
        "genuine_flip_rate": weighted_mean(metric_arrays["genuine_flip_rate"], weights),
        "impostor_diff_rate": weighted_mean(metric_arrays["impostor_diff_rate"], weights),
        "quality_gap": weighted_mean(metric_arrays["quality_gap"], weights),
        "near_zero_ratio_010": weighted_mean(metric_arrays["near_zero_ratio_010"], weights),
        "abs_confidence_mean": weighted_mean(metric_arrays["abs_confidence_mean"], weights),
        "balance_deviation": weighted_mean(np.abs(metric_arrays["bit_mean"] - 0.5), weights),
        "bit_entropy": weighted_mean(entropy, weights),
    }


def load_d4_params(config: dict[str, Any]) -> dict[str, Any]:
    params = {
        "w_conf": 0.3,
        "w_stab": 0.7,
        "eta": 0.04,
        "G": 768,
        "order": 6,
        "burn_in": 100,
        "confidence_power": 2.0,
        "seed_prefix": "stability",
        "num_ctm_seeds": 100,
    }
    path = Path(config["inputs"]["final_d4_config_json"]["path"])
    if path.exists():
        payload = read_json(path)
        selector = payload.get("selector", {})
        reliability = payload.get("reliability", {})
        matching = payload.get("matching", {})
        params.update(
            {
                "w_conf": reliability.get("w_conf", params["w_conf"]),
                "w_stab": reliability.get("w_stab", params["w_stab"]),
                "eta": selector.get("eta", params["eta"]),
                "G": selector.get("G", params["G"]),
                "order": selector.get("order", params["order"]),
                "burn_in": selector.get("burn_in", params["burn_in"]),
                "confidence_power": matching.get("confidence_power", params["confidence_power"]),
            }
        )
    params["num_ctm_seeds"] = int(config.get("runtime", {}).get("num_ctm_seeds", params["num_ctm_seeds"]))
    return params


def compute_reliability(train_arrays: dict[str, np.ndarray], d4_params: dict[str, Any]) -> np.ndarray:
    d4 = get_d4_adapter()
    return np.asarray(
        d4.compute_reliability_score(
            np.asarray(train_arrays["abs_confidence_mean"], dtype=np.float64),
            np.asarray(train_arrays["genuine_flip_rate"], dtype=np.float64),
            w_conf=float(d4_params["w_conf"]),
            w_stab=float(d4_params["w_stab"]),
        ),
        dtype=np.float32,
    )


def top_reliable_indices(reliability: np.ndarray, *, count: int) -> np.ndarray:
    rel = np.asarray(reliability, dtype=np.float64)
    count = max(0, min(int(count), int(rel.size)))
    if count == 0:
        return np.asarray([], dtype=np.int64)
    return np.argsort(-rel, kind="mergesort")[:count].astype(np.int64, copy=False)


def selected_frequency_from_pack(pack: Any, users: list[str], *, num_seeds: int, dim: int) -> np.ndarray:
    frequency = np.zeros(int(dim), dtype=np.float64)
    for seed_index in range(int(num_seeds)):
        for user_id in users:
            selected = np.asarray(pack.correct[int(seed_index)][str(user_id)], dtype=np.int64)
            frequency[selected] += 1.0
    return frequency


def selected_indices_from_available_sources(config: dict[str, Any], reliability: np.ndarray) -> dict[str, Any]:
    d4_params = load_d4_params(config)
    selected_count = int(d4_params["G"])
    source = "reconstructed_top_reliable_bits_from_final_d4_policy"
    final_audit_path = Path(config["inputs"]["final_d4_selected_bits_audit_csv"]["path"])
    audit_rows = read_csv_rows(final_audit_path) if final_audit_path.exists() else []
    if audit_rows:
        first_g = parse_float(audit_rows[0].get("G"))
        if not math.isnan(first_g):
            selected_count = int(first_g)
            source = "Final-D4-Freeze audit G plus reconstructed top reliable bits"
    selected = top_reliable_indices(reliability, count=selected_count)
    return {
        "available": bool(selected.size > 0),
        "selected_indices": selected,
        "selected_count": int(selected.size),
        "source": source,
        "selected_bit_loss_unavailable": bool(selected.size == 0),
    }
