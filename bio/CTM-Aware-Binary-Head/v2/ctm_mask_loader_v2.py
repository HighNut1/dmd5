from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from load_binary_head_v2_resources import (
    BASELINE_TRAIN_NPZ,
    RESULTS_DIR,
    get_d4_adapter,
    get_metric_utils,
    parse_float,
    read_csv_rows,
    read_json,
    write_csv,
)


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


def _audit_row(
    *,
    source_name: str,
    source_path: str | Path,
    selected_bits: np.ndarray | None,
    weights: np.ndarray | None,
    weights_fallback_uniform: bool,
    notes: str,
) -> dict[str, Any]:
    selected = np.asarray(selected_bits, dtype=np.int64) if selected_bits is not None else np.asarray([], dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64) if weights is not None else np.asarray([], dtype=np.float64)
    return {
        "source_name": source_name,
        "source_path": str(source_path),
        "selected_bits_available": bool(selected.size > 0),
        "weights_available": bool(w.size > 0 and not np.allclose(w, 1.0)),
        "weights_fallback_uniform": bool(weights_fallback_uniform),
        "num_selected_bits": int(selected.size),
        "selected_bit_min": int(np.min(selected)) if selected.size else "",
        "selected_bit_max": int(np.max(selected)) if selected.size else "",
        "weight_min": float(np.min(w)) if w.size else "",
        "weight_max": float(np.max(w)) if w.size else "",
        "weight_mean": float(np.mean(w)) if w.size else "",
        "weight_std": float(np.std(w)) if w.size else "",
        "notes": notes,
    }


def load_ctm_mask(config: dict[str, Any], *, write_audit: bool = True) -> dict[str, Any]:
    metric_utils = get_metric_utils()
    d4_params = load_d4_params(config)
    g_count = int(d4_params.get("G", 768))
    dim = int(config.get("model", {}).get("hash_dim", 1024))
    rows: list[dict[str, Any]] = []
    selected_indices: np.ndarray | None = None
    selected_weights: np.ndarray | None = None
    full_weights: np.ndarray | None = None
    full_reliability: np.ndarray | None = None
    source_name = "unavailable"
    source_path = Path(config["inputs"]["final_d4_dir"]["path"])
    notes: list[str] = []
    weights_fallback_uniform = False

    for key in ("ctm_aware_v2_mask_audit_csv", "ctm_aware_v1_mask_audit_csv"):
        audit = Path(str(config.get("inputs", {}).get(key, {}).get("path", "")))
        if audit.exists():
            try:
                old_rows = read_csv_rows(audit)
                if old_rows:
                    notes.append(
                        f"{key} loaded: source={old_rows[0].get('source_name')}, "
                        f"selected={old_rows[0].get('num_selected_bits')}, weights={old_rows[0].get('weights_available')}"
                    )
            except Exception as exc:
                notes.append(f"{key}_read_failed={type(exc).__name__}: {exc}")

    final_audit = Path(str(config.get("inputs", {}).get("final_d4_selected_bits_audit_csv", {}).get("path", "")))
    if final_audit.exists():
        try:
            audit_rows = read_csv_rows(final_audit)
            if audit_rows:
                first_g = parse_float(audit_rows[0].get("G"))
                if not math.isnan(first_g):
                    g_count = int(first_g)
                notes.append(f"Final-D4 selected-bit audit loaded with G={g_count}; explicit per-bit list not stored")
        except Exception as exc:
            notes.append(f"final_d4_selected_bits_audit_read_failed={type(exc).__name__}: {exc}")

    try:
        train_split = metric_utils.load_embedding_npz(BASELINE_TRAIN_NPZ, "train")
        if train_split.embeddings is None:
            raise ValueError("baseline train embeddings missing")
        train_bits = metric_utils.hard_sign_binary(train_split.embeddings)
        _, train_arrays, _ = metric_utils.compute_exact_per_bit_quality("train", train_split.embeddings, train_bits, train_split)
        full_reliability = compute_reliability(train_arrays, d4_params)
        dim = int(full_reliability.shape[0])
        selected_indices = top_reliable_indices(full_reliability, count=g_count)
        selected_weights = np.asarray(full_reliability[selected_indices], dtype=np.float32)
        full_weights = np.zeros(dim, dtype=np.float32)
        full_weights[selected_indices] = selected_weights
        source_name = "Final-D4-Freeze reconstructed_top_reliable_bits"
        source_path = Path(config["inputs"]["final_d4_config_json"]["path"])
        notes.append("selected bits reconstructed from train reliability and frozen D4 G")
    except Exception as exc:
        notes.append(f"reconstruction_failed={type(exc).__name__}: {exc}")

    if selected_indices is not None and selected_indices.size and (selected_weights is None or selected_weights.size == 0):
        selected_weights = np.ones(int(selected_indices.size), dtype=np.float32)
        full_weights = np.zeros(dim, dtype=np.float32)
        full_weights[selected_indices] = 1.0
        weights_fallback_uniform = True
        notes.append("weights unavailable; uniform weights fallback used")

    rows.append(
        _audit_row(
            source_name=source_name,
            source_path=source_path,
            selected_bits=selected_indices,
            weights=selected_weights,
            weights_fallback_uniform=weights_fallback_uniform,
            notes="; ".join(notes) if notes else "ok",
        )
    )
    if write_audit:
        write_csv(RESULTS_DIR / "ctm_mask_audit.csv", rows)

    available = bool(selected_indices is not None and selected_indices.size > 0)
    weights_available = bool(selected_weights is not None and selected_weights.size > 0 and not np.allclose(selected_weights, 1.0))
    weights_fallback_uniform = bool(available and selected_weights is not None and np.allclose(selected_weights, 1.0))
    return {
        "available": available,
        "selected_indices": np.asarray(selected_indices if selected_indices is not None else [], dtype=np.int64),
        "selected_weights": np.asarray(selected_weights if selected_weights is not None else [], dtype=np.float32),
        "full_weights": np.asarray(full_weights if full_weights is not None else np.asarray([], dtype=np.float32), dtype=np.float32),
        "full_reliability": np.asarray(full_reliability if full_reliability is not None else np.asarray([], dtype=np.float32), dtype=np.float32),
        "weights_available": weights_available,
        "weights_fallback_uniform": weights_fallback_uniform,
        "num_selected_bits": int(0 if selected_indices is None else selected_indices.size),
        "source_name": source_name,
        "source_path": str(source_path),
        "audit_rows": rows,
        "d4_params": d4_params,
        "notes": "; ".join(notes) if notes else "ok",
    }
