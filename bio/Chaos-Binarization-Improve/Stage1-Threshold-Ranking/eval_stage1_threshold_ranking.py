from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from d4_eval_adapter import evaluate_large_seed_block, prepare_d4_source, selected_metric_means
from embedding_loader import LoadedEmbeddingSplit
from metric_utils import build_all_pairs, pairwise_binary_metrics, summarize_hard_binary_metrics
from reliability_utils import compute_per_bit_quality_rows, compute_reliability_score, summarize_quality_rows


def run_model_inference(
    model: torch.nn.Module,
    embeddings: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    q_chunks: list[np.ndarray] = []
    tau_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(embeddings.shape[0]), int(batch_size)):
            end = min(int(embeddings.shape[0]), start + int(batch_size))
            batch = torch.from_numpy(np.asarray(embeddings[start:end], dtype=np.float32)).to(device)
            outputs = model(batch)
            q_chunks.append(outputs.q.detach().cpu().numpy().astype(np.float32, copy=False))
            tau_chunks.append(outputs.tau.detach().cpu().numpy().astype(np.float32, copy=False))
    q_values = np.concatenate(q_chunks, axis=0).astype(np.float32, copy=False)
    tau_values = np.concatenate(tau_chunks, axis=0).astype(np.float32, copy=False)
    hard_bits = (q_values >= 0.0).astype(np.uint8, copy=False)
    return q_values, hard_bits, tau_values


def _build_per_bit_delta_rows(
    *,
    group_name: str,
    test_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    baseline_map = {int(row["bit_index"]): row for row in baseline_rows}
    rows: list[dict[str, Any]] = []
    for row in test_rows:
        bit_index = int(row["bit_index"])
        baseline = baseline_map[bit_index]
        rows.append(
            {
                "group_name": str(group_name),
                "bit_index": bit_index,
                "bit_mean": float(row["bit_mean"]),
                "bit_balance_error": float(row["bit_balance_error"]),
                "near_zero_ratio_010": float(row["near_zero_ratio_010"]),
                "genuine_flip_rate": float(row["genuine_flip_rate"]),
                "impostor_diff_rate": float(row["impostor_diff_rate"]),
                "quality_gap": float(row["quality_gap"]),
                "delta_genuine_flip_vs_R0": float(row["genuine_flip_rate"]) - float(baseline["genuine_flip_rate"]),
                "delta_impostor_diff_vs_R0": float(row["impostor_diff_rate"]) - float(baseline["impostor_diff_rate"]),
                "delta_near_zero_vs_R0": float(row["near_zero_ratio_010"]) - float(baseline["near_zero_ratio_010"]),
            }
        )
    return rows


def _threshold_rows(
    *,
    group_name: str,
    threshold_type: str,
    tau_test: np.ndarray,
    stage0_train_context: dict[str, np.ndarray],
    test_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    baseline_map = {int(row["bit_index"]): row for row in baseline_rows}
    test_map = {int(row["bit_index"]): row for row in test_rows}
    rows: list[dict[str, Any]] = []

    tau_arr = np.asarray(tau_test, dtype=np.float32)
    if tau_arr.ndim == 1:
        tau_mean = tau_arr.astype(np.float64)
        tau_std = np.zeros_like(tau_mean)
        tau_min = tau_mean.copy()
        tau_max = tau_mean.copy()
        tau_abs_mean = np.abs(tau_mean)
        tau_abs_max = np.abs(tau_mean)
    else:
        tau_mean = np.mean(tau_arr, axis=0, dtype=np.float64)
        tau_std = np.std(tau_arr, axis=0, dtype=np.float64)
        tau_min = np.min(tau_arr, axis=0).astype(np.float64, copy=False)
        tau_max = np.max(tau_arr, axis=0).astype(np.float64, copy=False)
        tau_abs_mean = np.mean(np.abs(tau_arr), axis=0, dtype=np.float64)
        tau_abs_max = np.max(np.abs(tau_arr), axis=0).astype(np.float64, copy=False)

    for bit_index in range(int(tau_mean.shape[0])):
        baseline = baseline_map[bit_index]
        current = test_map[bit_index]
        rows.append(
            {
                "group_name": str(group_name),
                "threshold_type": str(threshold_type),
                "bit_index": int(bit_index),
                "tau_mean": float(tau_mean[bit_index]),
                "tau_std": float(tau_std[bit_index]),
                "tau_min": float(tau_min[bit_index]),
                "tau_max": float(tau_max[bit_index]),
                "tau_abs_mean": float(tau_abs_mean[bit_index]),
                "tau_abs_max": float(tau_abs_max[bit_index]),
                "train_near_zero_ratio_010": float(stage0_train_context["near_zero_ratio_010"][bit_index]),
                "train_genuine_flip_rate": float(stage0_train_context["genuine_flip_rate"][bit_index]),
                "train_impostor_diff_rate": float(stage0_train_context["impostor_diff_rate"][bit_index]),
                "test_delta_genuine_flip": float(current["genuine_flip_rate"]) - float(baseline["genuine_flip_rate"]),
                "test_delta_impostor_diff": float(current["impostor_diff_rate"]) - float(baseline["impostor_diff_rate"]),
                "test_delta_near_zero": float(current["near_zero_ratio_010"]) - float(baseline["near_zero_ratio_010"]),
            }
        )

    abs_values = tau_abs_mean.astype(np.float64, copy=False)
    if float(np.mean(abs_values)) < 0.01:
        interpretation = "threshold shift is tiny; behavior stays close to identity baseline"
    elif float(np.mean(abs_values)) < 0.05:
        interpretation = "threshold shift is moderate and still conservative"
    else:
        interpretation = "threshold shift is relatively large; check for threshold overfitting"

    shift_row = {
        "group_name": str(group_name),
        "threshold_abs_mean": float(np.mean(abs_values)),
        "threshold_abs_p95": float(np.percentile(abs_values, 95)),
        "threshold_abs_max": float(np.max(abs_values)),
        "num_bits_abs_tau_gt_005": int(np.sum(abs_values > 0.05)),
        "num_bits_abs_tau_gt_010": int(np.sum(abs_values > 0.10)),
        "num_bits_abs_tau_gt_020": int(np.sum(abs_values > 0.20)),
        "interpretation": interpretation,
    }
    return rows, shift_row


def evaluate_group(
    *,
    group_cfg: dict[str, Any],
    model: torch.nn.Module,
    train_split: LoadedEmbeddingSplit,
    test_split: LoadedEmbeddingSplit,
    train_pairs_sampled: dict[str, Any],
    test_pairs_all: dict[str, Any],
    stage0_train_context: dict[str, np.ndarray],
    baseline_test_quality_rows: list[dict[str, Any]] | None,
    frozen_reliability: np.ndarray,
    reference_r0: dict[str, Any] | None,
    final_d4_target: float,
    device: torch.device,
    global_cfg: dict[str, Any],
) -> dict[str, Any]:
    train_q, train_bits, train_tau = run_model_inference(model, train_split.embeddings, device=device)
    test_q, test_bits, test_tau = run_model_inference(model, test_split.embeddings, device=device)

    test_genuine = pairwise_binary_metrics(test_bits, test_pairs_all["genuine"]["a"], test_pairs_all["genuine"]["b"])
    test_impostor = pairwise_binary_metrics(test_bits, test_pairs_all["impostor"]["a"], test_pairs_all["impostor"]["b"])
    full1024_metrics = summarize_hard_binary_metrics(test_genuine["distances"], test_impostor["distances"])
    full_row = {
        "group_name": str(group_cfg["group_name"]),
        "model_type": str(group_cfg["model_type"]),
        "threshold_type": str(group_cfg["threshold_type"]),
        **full1024_metrics,
    }
    reference_full = full1024_metrics if reference_r0 is None else reference_r0["full1024"]
    tail_row = {
        "group_name": str(group_cfg["group_name"]),
        "genuine_p95": float(full1024_metrics["genuine_p95"]),
        "impostor_p5": float(full1024_metrics["impostor_p5"]),
        "impostor_p10": float(full1024_metrics["impostor_p10"]),
        "overlap_proxy": float(full1024_metrics["overlap_proxy"]),
        "delta_genuine_p95_vs_R0": float(full1024_metrics["genuine_p95"]) - float(reference_full["genuine_p95"]),
        "delta_impostor_p5_vs_R0": float(full1024_metrics["impostor_p5"]) - float(reference_full["impostor_p5"]),
        "delta_overlap_proxy_vs_R0": float(full1024_metrics["overlap_proxy"]) - float(reference_full["overlap_proxy"]),
    }

    train_quality_rows, train_quality_arrays = compute_per_bit_quality_rows(
        train_q,
        train_bits,
        train_pairs_sampled["genuine"],
        train_pairs_sampled["impostor"],
    )
    test_quality_rows, test_quality_arrays = compute_per_bit_quality_rows(
        test_q,
        test_bits,
        test_pairs_all["genuine"],
        test_pairs_all["impostor"],
    )
    baseline_quality_rows = test_quality_rows if baseline_test_quality_rows is None else baseline_test_quality_rows
    per_bit_rows = _build_per_bit_delta_rows(
        group_name=str(group_cfg["group_name"]),
        test_rows=test_quality_rows,
        baseline_rows=baseline_quality_rows,
    )
    quality_summary = summarize_quality_rows(test_quality_rows)

    threshold_rows, threshold_shift_row = _threshold_rows(
        group_name=str(group_cfg["group_name"]),
        threshold_type=str(group_cfg["threshold_type"]),
        tau_test=test_tau,
        stage0_train_context=stage0_train_context,
        test_rows=test_quality_rows,
        baseline_rows=baseline_quality_rows,
    )

    d4_cfg = dict(global_cfg["d4_selector"])
    source_abs_z = prepare_d4_source(
        test_split,
        test_q,
        test_bits,
        np.abs(np.asarray(test_split.embeddings, dtype=np.float32)),
        confidence_power=float(d4_cfg["confidence_power"]),
    )
    source_abs_q = prepare_d4_source(
        test_split,
        test_q,
        test_bits,
        np.abs(test_q),
        confidence_power=float(d4_cfg["confidence_power"]),
    )

    frozen_abs_z, _, frozen_pack = evaluate_large_seed_block(
        source_abs_z,
        frozen_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
    )
    frozen_abs_q, _, _ = evaluate_large_seed_block(
        source_abs_q,
        frozen_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
        selected_pack=frozen_pack,
    )

    frozen_rows = []
    for confidence_source, aggregate in (("abs_z", frozen_abs_z), ("abs_q", frozen_abs_q)):
        frozen_rows.append(
            {
                "group_name": str(group_cfg["group_name"]),
                "confidence_source": f"frozen_d4_conf_{confidence_source}",
                "large_100_stolen_key_eer": float(aggregate["ctm_weighted_eer"]),
                "unknown_key_eer": float(aggregate["unknown_key_eer"]),
                "revocation": float(aggregate["revocation_unlinkability"]),
                "ctm_weighted_genuine_mean": float(aggregate["ctm_weighted_genuine_mean"]),
                "ctm_weighted_impostor_mean": float(aggregate["ctm_weighted_impostor_mean"]),
                "ctm_weighted_gap": float(aggregate["ctm_weighted_gap"]),
                "ctm_unweighted_eer": float(aggregate["ctm_unweighted_eer"]),
                "num_seeds": int(d4_cfg["num_ctm_seeds"]),
                "status": "ok",
                "notes": "frozen selected indices with confidence-weighted hamming",
            }
        )

    recomputed_reliability = compute_reliability_score(
        train_quality_arrays["abs_confidence_mean"],
        train_quality_arrays["genuine_flip_rate"],
        w_conf=float(d4_cfg["w_conf"]),
        w_stab=float(d4_cfg["w_stab"]),
    )
    recomputed_abs_q, _, recomputed_pack = evaluate_large_seed_block(
        source_abs_q,
        recomputed_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
    )
    selected_quality = selected_metric_means(
        {
            "selected_genuine_flip_mean": test_quality_arrays["genuine_flip_rate"],
            "selected_impostor_diff_mean": test_quality_arrays["impostor_diff_rate"],
            "selected_near_zero_ratio_010_mean": test_quality_arrays["near_zero_ratio_010"],
        },
        source_abs_q.users,
        recomputed_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
        selected_pack=recomputed_pack,
    )
    recomputed_row = {
        "group_name": str(group_cfg["group_name"]),
        "large_100_stolen_key_eer": float(recomputed_abs_q["ctm_weighted_eer"]),
        "unknown_key_eer": float(recomputed_abs_q["unknown_key_eer"]),
        "revocation": float(recomputed_abs_q["revocation_unlinkability"]),
        "ctm_weighted_genuine_mean": float(recomputed_abs_q["ctm_weighted_genuine_mean"]),
        "ctm_weighted_impostor_mean": float(recomputed_abs_q["ctm_weighted_impostor_mean"]),
        "ctm_weighted_gap": float(recomputed_abs_q["ctm_weighted_gap"]),
        "ctm_unweighted_eer": float(recomputed_abs_q["ctm_unweighted_eer"]),
        "selected_genuine_flip_mean": float(selected_quality["selected_genuine_flip_mean"]),
        "selected_impostor_diff_mean": float(selected_quality["selected_impostor_diff_mean"]),
        "selected_near_zero_ratio_010_mean": float(selected_quality["selected_near_zero_ratio_010_mean"]),
        "status": "ok",
        "notes": "train-only reliability recomputed from model q/b",
    }

    summary_fields = {
        "group_name": str(group_cfg["group_name"]),
        "model_type": str(group_cfg["model_type"]),
        "threshold_type": str(group_cfg["threshold_type"]),
        "full1024_eer": float(full1024_metrics["eer"]),
        "full1024_genuine_mean": float(full1024_metrics["genuine_mean"]),
        "full1024_genuine_p95": float(full1024_metrics["genuine_p95"]),
        "full1024_impostor_mean": float(full1024_metrics["impostor_mean"]),
        "full1024_impostor_p5": float(full1024_metrics["impostor_p5"]),
        "full1024_overlap_proxy": float(full1024_metrics["overlap_proxy"]),
        "frozen_d4_abs_z_stolen_key_eer": float(frozen_abs_z["ctm_weighted_eer"]),
        "frozen_d4_abs_z_unknown_key_eer": float(frozen_abs_z["unknown_key_eer"]),
        "frozen_d4_abs_z_revocation": float(frozen_abs_z["revocation_unlinkability"]),
        "frozen_d4_abs_q_stolen_key_eer": float(frozen_abs_q["ctm_weighted_eer"]),
        "frozen_d4_abs_q_unknown_key_eer": float(frozen_abs_q["unknown_key_eer"]),
        "frozen_d4_abs_q_revocation": float(frozen_abs_q["revocation_unlinkability"]),
        "recomputed_d4_stolen_key_eer": float(recomputed_abs_q["ctm_weighted_eer"]),
        "recomputed_d4_unknown_key_eer": float(recomputed_abs_q["unknown_key_eer"]),
        "recomputed_d4_revocation": float(recomputed_abs_q["revocation_unlinkability"]),
        "delta_full1024_eer_vs_R0": float(full1024_metrics["eer"]) - float(reference_full["eer"]),
        "delta_overlap_proxy_vs_R0": float(full1024_metrics["overlap_proxy"]) - float(reference_full["overlap_proxy"]),
        "delta_frozen_d4_abs_q_vs_final_d4": float(frozen_abs_q["ctm_weighted_eer"]) - float(final_d4_target),
        "delta_recomputed_d4_vs_final_d4": float(recomputed_abs_q["ctm_weighted_eer"]) - float(final_d4_target),
        "guardrail_unknown_passed": bool(recomputed_abs_q["unknown_key_eer"] <= 0.001 and frozen_abs_q["unknown_key_eer"] <= 0.001),
        "guardrail_revocation_passed": bool(recomputed_abs_q["revocation_unlinkability"] >= 0.396 and frozen_abs_q["revocation_unlinkability"] >= 0.396),
        **quality_summary,
    }

    return {
        "group_name": str(group_cfg["group_name"]),
        "full1024_row": full_row,
        "tail_row": tail_row,
        "train_quality_rows": train_quality_rows,
        "test_quality_rows": test_quality_rows,
        "test_quality_arrays": test_quality_arrays,
        "per_bit_rows": per_bit_rows,
        "threshold_rows": threshold_rows,
        "threshold_shift_row": threshold_shift_row,
        "frozen_rows": frozen_rows,
        "recomputed_row": recomputed_row,
        "summary_fields": summary_fields,
    }


def make_train_eval_pairs(train_split: LoadedEmbeddingSplit, seed: int = 20260504) -> dict[str, Any]:
    return build_all_pairs(
        train_split,
        max_genuine_pairs=200000,
        max_impostor_pairs=200000,
        seed=int(seed),
    )


def make_test_eval_pairs(test_split: LoadedEmbeddingSplit) -> dict[str, Any]:
    return build_all_pairs(test_split)
