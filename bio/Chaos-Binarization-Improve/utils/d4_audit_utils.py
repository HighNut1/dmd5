from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
SEED_PREFIXES = ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    out = np.empty(arr.shape[0], dtype=np.float64)
    out[order] = np.arange(arr.shape[0], dtype=np.float64)
    return out / float(arr.shape[0] - 1)


def normalize_score(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-6:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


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
    params = {"order": int(order), "burn_in": int(burn_in)}
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", params)
    return chebyshev_sequence(seed, int(dim), order=int(order), burn_in=int(burn_in))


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


def select_confidence_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    G: int,
    reliability: np.ndarray,
    *,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=int(order), burn_in=int(burn_in))
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(G)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(G)].astype(np.int64, copy=False)


def reconstruct_d4_quality_rows(
    users: list[str],
    train_arrays: dict[str, np.ndarray],
    test_arrays: dict[str, np.ndarray],
    selector_cfg: dict[str, Any],
    audit_reference_rows: dict[tuple[str, int], dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    conf = np.asarray(train_arrays["abs_confidence_mean"], dtype=np.float64)
    flip = np.asarray(train_arrays["genuine_flip_rate"], dtype=np.float64)
    stability = 1.0 - flip
    formula_score = (
        float(selector_cfg["w_conf"]) * rank_percentile(conf)
        + float(selector_cfg["w_stab"]) * rank_percentile(stability)
    )
    reliability = rank_percentile(formula_score).astype(np.float32)

    quality_rows: list[dict[str, Any]] = []
    compare_rows: list[dict[str, Any]] = []
    conf_diffs: list[float] = []
    flip_diffs: list[float] = []
    dim = int(selector_cfg["binary_length"])
    G = int(selector_cfg["G"])
    eta = float(selector_cfg["eta"])
    order = int(selector_cfg["order"])
    burn_in = int(selector_cfg["burn_in"])

    metrics = {
        "genuine_flip_rate": ("lower_is_better", np.asarray(test_arrays["genuine_flip_rate"], dtype=np.float64)),
        "impostor_diff_rate": ("higher_is_better", np.asarray(test_arrays["impostor_diff_rate"], dtype=np.float64)),
        "near_zero_ratio_010": ("lower_is_better", np.asarray(test_arrays["near_zero_ratio_010"], dtype=np.float64)),
        "bit_quality_score": ("higher_is_better", np.asarray(test_arrays["bit_quality_score"], dtype=np.float64)),
    }

    train_conf = conf
    train_flip = flip
    low_impdiff_top50 = selector_cfg["bad_sets"]["low_impdiff_bottom50"]
    low_impdiff_top100 = selector_cfg["bad_sets"]["low_impdiff_bottom100"]

    for seed_prefix in selector_cfg["seed_prefixes"]:
        for ctm_seed_idx in range(int(selector_cfg["num_ctm_seeds"])):
            ctm_seed = f"{ctm_master_key(ctm_seed_idx, seed_prefix)}::{VERSION_ID}"
            selected_lists: list[np.ndarray] = []
            unselected_lists: list[np.ndarray] = []
            for user_id in users:
                selected = select_confidence_chaos_bits(
                    user_id,
                    ctm_seed,
                    dim,
                    G,
                    reliability,
                    eta=eta,
                    order=order,
                    burn_in=burn_in,
                )
                selected_lists.append(selected)
                selected_mask = np.zeros(dim, dtype=bool)
                selected_mask[selected] = True
                unselected_lists.append(np.flatnonzero(~selected_mask).astype(np.int64, copy=False))
            flat_selected = np.concatenate(selected_lists).astype(np.int64, copy=False)
            flat_unselected = np.concatenate(unselected_lists).astype(np.int64, copy=False)

            selected_train_confidence_mean = float(np.mean(train_conf[flat_selected]))
            selected_train_genuine_flip_mean = float(np.mean(train_flip[flat_selected]))
            audit_row = None if audit_reference_rows is None else audit_reference_rows.get((seed_prefix, int(ctm_seed_idx)))
            if audit_row is not None:
                if audit_row.get("selected_train_confidence_mean") not in ("", None):
                    conf_diffs.append(abs(selected_train_confidence_mean - float(audit_row["selected_train_confidence_mean"])))
                if audit_row.get("selected_train_genuine_flip_mean") not in ("", None):
                    flip_diffs.append(abs(selected_train_genuine_flip_mean - float(audit_row["selected_train_genuine_flip_mean"])))

            selected_metrics = {name: float(np.mean(values[flat_selected])) for name, (_, values) in metrics.items()}
            unselected_metrics = {name: float(np.mean(values[flat_unselected])) for name, (_, values) in metrics.items()}

            row = {
                "seed_prefix": seed_prefix,
                "ctm_seed": int(ctm_seed_idx),
                "G": int(G),
                "selected_indices_available": True,
                "selected_genuine_flip_mean": selected_metrics["genuine_flip_rate"],
                "selected_impostor_diff_mean": selected_metrics["impostor_diff_rate"],
                "selected_near_zero_ratio_010_mean": selected_metrics["near_zero_ratio_010"],
                "selected_quality_score_mean": selected_metrics["bit_quality_score"],
                "unselected_genuine_flip_mean": unselected_metrics["genuine_flip_rate"],
                "unselected_impostor_diff_mean": unselected_metrics["impostor_diff_rate"],
                "unselected_near_zero_ratio_010_mean": unselected_metrics["near_zero_ratio_010"],
                "unselected_quality_score_mean": unselected_metrics["bit_quality_score"],
                "selected_train_confidence_mean": selected_train_confidence_mean,
                "selected_train_genuine_flip_mean": selected_train_genuine_flip_mean,
                "selected_top50_bad_flip_ratio": float(np.mean(np.isin(flat_selected, list(selector_cfg["bad_sets"]["high_flip_top50"])))),
                "selected_top100_bad_flip_ratio": float(np.mean(np.isin(flat_selected, list(selector_cfg["bad_sets"]["high_flip_top100"])))),
                "selected_top50_near_zero_ratio": float(np.mean(np.isin(flat_selected, list(selector_cfg["bad_sets"]["near_zero_top50"])))),
                "selected_top100_near_zero_ratio": float(np.mean(np.isin(flat_selected, list(selector_cfg["bad_sets"]["near_zero_top100"])))),
                "selected_top50_low_impdiff_ratio": float(np.mean(np.isin(flat_selected, list(low_impdiff_top50)))),
                "selected_top100_low_impdiff_ratio": float(np.mean(np.isin(flat_selected, list(low_impdiff_top100)))),
                "selected_top50_low_quality_ratio": float(np.mean(np.isin(flat_selected, list(selector_cfg["bad_sets"]["low_quality_bottom50"])))),
                "selected_top100_low_quality_ratio": float(np.mean(np.isin(flat_selected, list(selector_cfg["bad_sets"]["low_quality_bottom100"])))),
                "status": "ok",
                "notes": "selected/unselected quality uses test per-bit metrics; train confidence/flip included for frozen-audit alignment",
            }
            quality_rows.append(row)

            for metric_name, (better_direction, _) in metrics.items():
                selected_value = selected_metrics[metric_name]
                unselected_value = unselected_metrics[metric_name]
                if better_direction == "lower_is_better":
                    selected_better = bool(selected_value < unselected_value)
                else:
                    selected_better = bool(selected_value > unselected_value)
                compare_rows.append(
                    {
                        "seed_prefix": seed_prefix,
                        "ctm_seed": int(ctm_seed_idx),
                        "metric_name": metric_name,
                        "selected_value": selected_value,
                        "unselected_value": unselected_value,
                        "delta_selected_minus_unselected": float(selected_value - unselected_value),
                        "better_direction": better_direction,
                        "selected_better": selected_better,
                        "status": "ok",
                        "notes": "selected/unselected computed over user-conditioned selected instances",
                    }
                )

    summary = {
        "selected_indices_available": True,
        "num_rows": len(quality_rows),
        "reconstruction_method": "frozen chebyshev selector rebuilt from Final-D4-Freeze logic",
        "train_confidence_alignment_max_abs_diff": float(max(conf_diffs)) if conf_diffs else None,
        "train_genuine_flip_alignment_max_abs_diff": float(max(flip_diffs)) if flip_diffs else None,
        "train_confidence_alignment_mean_abs_diff": float(np.mean(conf_diffs)) if conf_diffs else None,
        "train_genuine_flip_alignment_mean_abs_diff": float(np.mean(flip_diffs)) if flip_diffs else None,
    }
    return quality_rows, compare_rows, summary
