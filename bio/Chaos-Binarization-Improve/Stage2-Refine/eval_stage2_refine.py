from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from d4_eval_adapter import SelectedIndexPack, evaluate_large_seed_block, prepare_d4_source, selected_metric_means
from embedding_loader import LoadedEmbeddingSplit
from hard_negative_sampler import HardNegativePool, summarize_hard_negative_shift
from metric_utils import build_all_pairs, pairwise_binary_metrics, summarize_hard_binary_metrics
from reliability_utils import compute_per_bit_quality_rows, compute_reliability_score, summarize_quality_rows


def run_model_inference(
    model: torch.nn.Module,
    embeddings: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    q_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(embeddings.shape[0]), int(batch_size)):
            end = min(int(embeddings.shape[0]), start + int(batch_size))
            batch = torch.from_numpy(np.asarray(embeddings[start:end], dtype=np.float32)).to(device)
            outputs = model(batch)
            q_chunks.append(outputs.q.detach().cpu().numpy().astype(np.float32, copy=False))
    q_values = np.concatenate(q_chunks, axis=0).astype(np.float32, copy=False)
    hard_bits = (q_values >= 0.0).astype(np.uint8, copy=False)
    return q_values, hard_bits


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


def _cosine_stats(q_values: np.ndarray, z_values: np.ndarray) -> tuple[float, float]:
    q = np.asarray(q_values, dtype=np.float64)
    z = np.asarray(z_values, dtype=np.float64)
    denom = np.linalg.norm(q, axis=1) * np.linalg.norm(z, axis=1)
    denom = np.clip(denom, a_min=1e-12, a_max=None)
    cosine = np.sum(q * z, axis=1) / denom
    return float(np.mean(cosine)), float(np.min(cosine))


def _masked_rate(values: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return math.nan
    return float(np.mean(values[mask]))


def _logit_shift_row(group_name: str, q_values: np.ndarray, z_values: np.ndarray, far_threshold: float) -> dict[str, Any]:
    shift = np.asarray(q_values, dtype=np.float32) - np.asarray(z_values, dtype=np.float32)
    abs_shift = np.abs(shift).astype(np.float64, copy=False).reshape(-1)
    before = np.asarray(z_values, dtype=np.float32)
    after = np.asarray(q_values, dtype=np.float32)
    mean_cos, min_cos = _cosine_stats(after, before)
    flips = (after >= 0.0) != (before >= 0.0)
    far_mask = np.abs(before) > float(far_threshold)
    near_mask = ~far_mask
    return {
        "group_name": str(group_name),
        "logit_shift_abs_mean": float(np.mean(abs_shift)),
        "logit_shift_abs_p50": float(np.percentile(abs_shift, 50)),
        "logit_shift_abs_p95": float(np.percentile(abs_shift, 95)),
        "logit_shift_abs_max": float(np.max(abs_shift)),
        "cosine_q_z_mean": float(mean_cos),
        "cosine_q_z_min": float(min_cos),
        "near_zero_ratio_010_before": float(np.mean(np.abs(before) < 0.10)),
        "near_zero_ratio_010_after": float(np.mean(np.abs(after) < 0.10)),
        "bit_flip_rate_vs_identity": float(np.mean(flips)),
        "far_bit_flip_rate": _masked_rate(flips, far_mask),
        "near_bit_flip_rate": _masked_rate(flips, near_mask),
    }


def _full_eval_row(group_cfg: dict[str, Any], protocol: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "group_name": str(group_cfg["group_name"]),
        "model_type": str(group_cfg["model_type"]),
        "protocol": str(protocol),
        **metrics,
    }


def _unknown_guardrail_row(
    group_name: str,
    frozen_abs_z: dict[str, Any],
    frozen_abs_q: dict[str, Any],
    recomputed_row: dict[str, Any],
) -> dict[str, Any]:
    abs_z_unknown = float(frozen_abs_z["unknown_key_eer"])
    abs_q_unknown = float(frozen_abs_q["unknown_key_eer"])
    recomputed_unknown = float(recomputed_row["unknown_key_eer"])
    max_unknown = max(abs_z_unknown, abs_q_unknown, recomputed_unknown)
    fail_modes: list[str] = []
    if abs_z_unknown > 0.001:
        fail_modes.append("abs_z")
    if abs_q_unknown > 0.001:
        fail_modes.append("abs_q")
    if recomputed_unknown > 0.001:
        fail_modes.append("recomputed")
    if not fail_modes:
        status = "passed"
        failure_mode = "passed_all"
    elif float(recomputed_row["large_100_stolen_key_eer"]) <= 0.0715:
        status = "diagnostic_only_not_candidate"
        failure_mode = "+".join(fail_modes)
    else:
        status = "failed_guardrail"
        failure_mode = "+".join(fail_modes)
    return {
        "group_name": str(group_name),
        "frozen_abs_z_unknown_key_eer": abs_z_unknown,
        "frozen_abs_q_unknown_key_eer": abs_q_unknown,
        "recomputed_unknown_key_eer": recomputed_unknown,
        "unknown_guardrail_passed_abs_z": bool(abs_z_unknown <= 0.001),
        "unknown_guardrail_passed_abs_q": bool(abs_q_unknown <= 0.001),
        "unknown_guardrail_passed_recomputed": bool(recomputed_unknown <= 0.001),
        "max_unknown_key_eer": float(max_unknown),
        "unknown_failure_mode": failure_mode,
        "status": status,
    }


def _hard_negative_row(
    *,
    group_cfg: dict[str, Any],
    hard_negative_pool: HardNegativePool | None,
    train_bits_after: np.ndarray,
    allpairs_metrics: dict[str, Any],
) -> dict[str, Any]:
    if not bool(group_cfg.get("hard_negative", False)) or hard_negative_pool is None:
        return {
            "group_name": str(group_cfg["group_name"]),
            "hard_negative": False,
            "hard_negative_topk": int(group_cfg.get("hard_negative_topk", 0)),
            "hard_negative_prob": float(group_cfg.get("hard_negative_prob", 0.0)),
            "random_negative_prob": float(group_cfg.get("random_negative_prob", 1.0)),
            "num_hard_negative_users_per_user": 0.0,
            "train_hard_negative_distance_mean_before": math.nan,
            "train_hard_negative_distance_mean_after": math.nan,
            "train_hard_negative_distance_p5_before": math.nan,
            "train_hard_negative_distance_p5_after": math.nan,
            "test_impostor_p5": float(allpairs_metrics["impostor_p5"]),
            "test_impostor_p1": float(allpairs_metrics["impostor_p1"]),
            "interpretation": "hard negative not used",
        }

    summary = summarize_hard_negative_shift(hard_negative_pool, train_bits_after)
    improved_p5 = (
        float(summary["train_hard_negative_distance_p5_after"]) > float(summary["train_hard_negative_distance_p5_before"])
        if not math.isnan(float(summary["train_hard_negative_distance_p5_before"])) and not math.isnan(float(summary["train_hard_negative_distance_p5_after"]))
        else False
    )
    interpretation = "hard negative raised sampled low-tail distances" if improved_p5 else "hard negative effect is limited on sampled low-tail pairs"
    return {
        "group_name": str(group_cfg["group_name"]),
        "hard_negative": True,
        "hard_negative_topk": int(group_cfg.get("hard_negative_topk", 0)),
        "hard_negative_prob": float(group_cfg.get("hard_negative_prob", 0.0)),
        "random_negative_prob": float(group_cfg.get("random_negative_prob", 0.0)),
        "num_hard_negative_users_per_user": float(hard_negative_pool.meta.get("num_hard_negative_users_per_user", 0.0)),
        **summary,
        "test_impostor_p5": float(allpairs_metrics["impostor_p5"]),
        "test_impostor_p1": float(allpairs_metrics["impostor_p1"]),
        "interpretation": interpretation,
    }


def evaluate_group(
    *,
    group_cfg: dict[str, Any],
    model: torch.nn.Module,
    train_split: LoadedEmbeddingSplit,
    test_split: LoadedEmbeddingSplit,
    train_pairs_sampled: dict[str, Any],
    test_pairs_all: dict[str, Any],
    frozen_gate_pairs: dict[str, Any],
    baseline_test_quality_rows: list[dict[str, Any]] | None,
    frozen_reliability: np.ndarray,
    reference_r0: dict[str, Any] | None,
    final_d4_target: float,
    frozen_selected_pack: SelectedIndexPack,
    device: torch.device,
    global_cfg: dict[str, Any],
    hard_negative_pool: HardNegativePool | None = None,
) -> dict[str, Any]:
    train_q, train_bits = run_model_inference(model, train_split.embeddings, device=device)
    test_q, test_bits = run_model_inference(model, test_split.embeddings, device=device)

    gate_genuine = pairwise_binary_metrics(test_bits, frozen_gate_pairs["genuine"]["a"], frozen_gate_pairs["genuine"]["b"])
    gate_impostor = pairwise_binary_metrics(test_bits, frozen_gate_pairs["impostor"]["a"], frozen_gate_pairs["impostor"]["b"])
    gate_metrics = summarize_hard_binary_metrics(gate_genuine["distances"], gate_impostor["distances"])

    test_genuine = pairwise_binary_metrics(test_bits, test_pairs_all["genuine"]["a"], test_pairs_all["genuine"]["b"])
    test_impostor = pairwise_binary_metrics(test_bits, test_pairs_all["impostor"]["a"], test_pairs_all["impostor"]["b"])
    allpairs_metrics = summarize_hard_binary_metrics(test_genuine["distances"], test_impostor["distances"])

    reference_all = allpairs_metrics if reference_r0 is None else reference_r0["all_pairs"]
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
    logit_shift_row = _logit_shift_row(
        str(group_cfg["group_name"]),
        test_q,
        np.asarray(test_split.embeddings, dtype=np.float32),
        far_threshold=float(group_cfg.get("far_threshold", 0.2)),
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

    frozen_abs_z, _, _ = evaluate_large_seed_block(
        source_abs_z,
        frozen_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
        selected_pack=frozen_selected_pack,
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
        selected_pack=frozen_selected_pack,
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

    frozen_abs_z_row = next(row for row in frozen_rows if row["confidence_source"] == "frozen_d4_conf_abs_z")
    frozen_abs_q_row = next(row for row in frozen_rows if row["confidence_source"] == "frozen_d4_conf_abs_q")
    unknown_guardrail_row = _unknown_guardrail_row(
        str(group_cfg["group_name"]),
        frozen_abs_z_row,
        frozen_abs_q_row,
        recomputed_row,
    )
    hard_negative_row = _hard_negative_row(
        group_cfg=group_cfg,
        hard_negative_pool=hard_negative_pool,
        train_bits_after=train_bits,
        allpairs_metrics=allpairs_metrics,
    )

    summary_fields = {
        "group_name": str(group_cfg["group_name"]),
        "model_type": str(group_cfg["model_type"]),
        "full1024_gate_eer": float(gate_metrics["eer"]),
        "full1024_allpairs_eer": float(allpairs_metrics["eer"]),
        "full1024_genuine_mean": float(allpairs_metrics["genuine_mean"]),
        "full1024_genuine_p95": float(allpairs_metrics["genuine_p95"]),
        "full1024_impostor_mean": float(allpairs_metrics["impostor_mean"]),
        "full1024_impostor_p5": float(allpairs_metrics["impostor_p5"]),
        "full1024_overlap_proxy": float(allpairs_metrics["overlap_proxy"]),
        "frozen_d4_abs_z_stolen_key_eer": float(frozen_abs_z["ctm_weighted_eer"]),
        "frozen_d4_abs_z_unknown_key_eer": float(frozen_abs_z["unknown_key_eer"]),
        "frozen_d4_abs_z_revocation": float(frozen_abs_z["revocation_unlinkability"]),
        "frozen_d4_abs_q_stolen_key_eer": float(frozen_abs_q["ctm_weighted_eer"]),
        "frozen_d4_abs_q_unknown_key_eer": float(frozen_abs_q["unknown_key_eer"]),
        "frozen_d4_abs_q_revocation": float(frozen_abs_q["revocation_unlinkability"]),
        "recomputed_d4_stolen_key_eer": float(recomputed_abs_q["ctm_weighted_eer"]),
        "recomputed_d4_unknown_key_eer": float(recomputed_abs_q["unknown_key_eer"]),
        "recomputed_d4_revocation": float(recomputed_abs_q["revocation_unlinkability"]),
        "max_unknown_key_eer": float(unknown_guardrail_row["max_unknown_key_eer"]),
        "unknown_guardrail_passed": bool(unknown_guardrail_row["max_unknown_key_eer"] <= 0.001),
        "delta_allpairs_eer_vs_R0": float(allpairs_metrics["eer"]) - float(reference_all["eer"]),
        "delta_overlap_proxy_vs_R0": float(allpairs_metrics["overlap_proxy"]) - float(reference_all["overlap_proxy"]),
        "delta_frozen_d4_abs_q_vs_final_d4": float(frozen_abs_q["ctm_weighted_eer"]) - float(final_d4_target),
        "delta_recomputed_d4_vs_final_d4": float(recomputed_abs_q["ctm_weighted_eer"]) - float(final_d4_target),
        "guardrail_unknown_passed": bool(unknown_guardrail_row["max_unknown_key_eer"] <= 0.001),
        "guardrail_revocation_passed": bool(float(frozen_abs_q["revocation_unlinkability"]) >= 0.396 and float(recomputed_abs_q["revocation_unlinkability"]) >= 0.396),
        "bit_flip_rate_vs_identity": float(logit_shift_row["bit_flip_rate_vs_identity"]),
        "far_bit_flip_rate": float(logit_shift_row["far_bit_flip_rate"]),
        "near_bit_flip_rate": float(logit_shift_row["near_bit_flip_rate"]),
        "logit_shift_abs_mean": float(logit_shift_row["logit_shift_abs_mean"]),
        "logit_shift_abs_p95": float(logit_shift_row["logit_shift_abs_p95"]),
        "cosine_q_z_mean": float(logit_shift_row["cosine_q_z_mean"]),
        **quality_summary,
    }

    return {
        "gate_row": _full_eval_row(group_cfg, "frozen_gate", gate_metrics),
        "allpairs_row": _full_eval_row(group_cfg, "all_pairs", allpairs_metrics),
        "train_quality_rows": train_quality_rows,
        "test_quality_rows": test_quality_rows,
        "test_quality_arrays": test_quality_arrays,
        "per_bit_rows": per_bit_rows,
        "logit_shift_row": logit_shift_row,
        "frozen_rows": frozen_rows,
        "recomputed_row": recomputed_row,
        "unknown_guardrail_row": unknown_guardrail_row,
        "hard_negative_row": hard_negative_row,
        "summary_fields": summary_fields,
    }


def make_train_eval_pairs(train_split: LoadedEmbeddingSplit, seed: int = 20260504) -> dict[str, Any]:
    return build_all_pairs(train_split, max_genuine_pairs=200000, max_impostor_pairs=200000, seed=int(seed))


def make_test_eval_pairs(test_split: LoadedEmbeddingSplit) -> dict[str, Any]:
    return build_all_pairs(test_split)

