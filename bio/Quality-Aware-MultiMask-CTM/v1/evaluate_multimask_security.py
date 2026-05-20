from __future__ import annotations

import math
from typing import Any

import numpy as np

from build_multimask_templates import (
    REFERENCE_VALUES,
    ROOT,
    compute_roc_eer_auc,
    get_mask_weights,
    pairwise_mask_overlap,
    security_cost_level,
    wrong_masks_for_config,
    write_csv,
)
from score_fusion import fuse_matrix


def _mismatched_distances(
    hard_pm1: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    left_mask: list[int],
    right_mask: list[int],
    weights: np.ndarray | None,
    chunk_size: int = 8192,
) -> np.ndarray:
    lm = np.asarray(left_mask, dtype=np.int64)
    rm = np.asarray(right_mask, dtype=np.int64)
    if lm.size != rm.size:
        G = min(lm.size, rm.size)
        lm = lm[:G]
        rm = rm[:G]
    if weights is not None:
        w = np.asarray(weights[: lm.size], dtype=np.float32)
        w = np.clip(np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0), 1e-6, None)
        denom = float(np.sum(w) + 1e-6)
    else:
        w = None
        denom = float(lm.size)
    out = np.empty(int(left.size), dtype=np.float32)
    for start in range(0, int(left.size), int(chunk_size)):
        end = min(start + int(chunk_size), int(left.size))
        a = hard_pm1[left[start:end]][:, lm]
        b = hard_pm1[right[start:end]][:, rm]
        mismatch = (a != b).astype(np.float32, copy=False)
        out[start:end] = np.mean(mismatch, axis=1) if w is None else (mismatch @ w) / denom
    return out


def _security_for_row(
    row: dict[str, Any],
    entry: dict[str, Any],
    source: Any,
    test_pairs: dict[str, Any],
    quality_rows: list[dict[str, Any]],
    distance_cache: dict[str, Any],
) -> dict[str, Any]:
    config_name = row["config_name"]
    weighting = row["distance_weighting"]
    fusion_method = row["fusion_method"]
    key = f"{config_name}::{weighting}::{fusion_method}"
    cached = distance_cache[key]
    correct_genuine = np.asarray(cached["test_genuine"], dtype=np.float32)
    threshold = float(cached["threshold_at_eer"])
    masks = entry["masks"]
    unknown_masks = wrong_masks_for_config(config_name, masks, "unknown", num_bits=source.num_bits)
    revocation_masks = wrong_masks_for_config(config_name, masks, "revocation", num_bits=source.num_bits)
    unknown_cols: list[np.ndarray] = []
    rev_cols: list[np.ndarray] = []
    for mask, unknown_mask, rev_mask in zip(masks, unknown_masks, revocation_masks):
        weights = get_mask_weights(mask, quality_rows, weighting)
        unknown_cols.append(
            _mismatched_distances(
                source.hard_pm1,
                test_pairs["impostor_left"],
                test_pairs["impostor_right"],
                mask,
                unknown_mask,
                weights,
            )
        )
        rev_cols.append(
            _mismatched_distances(
                source.hard_pm1,
                test_pairs["genuine_left"],
                test_pairs["genuine_right"],
                mask,
                rev_mask,
                weights,
            )
        )
    unknown_matrix = np.stack(unknown_cols, axis=1)
    rev_matrix = np.stack(rev_cols, axis=1)
    fusion_weights = np.asarray(cached.get("fusion_weights", np.full(len(masks), 1.0 / len(masks))), dtype=np.float32)
    method = "mean" if fusion_method == "single" else fusion_method
    unknown_attack = fuse_matrix(unknown_matrix, method, fusion_weights)
    revocation_dist = fuse_matrix(rev_matrix, method, fusion_weights)
    unknown = compute_roc_eer_auc(correct_genuine, unknown_attack)
    revocation = float(np.mean(revocation_dist) - np.mean(correct_genuine))
    overlaps = pairwise_mask_overlap(masks)
    union = set()
    for mask in masks:
        union.update(int(i) for i in mask)
    avg_overlap = float(np.mean(overlaps)) if overlaps else 0.0
    union_ratio = float(len(union)) / float(source.num_bits)
    cost = security_cost_level(int(row["K"]), union_ratio, avg_overlap)
    unknown_eer = float(unknown["eer"])
    fixed_far = float(np.mean(unknown_attack <= threshold)) if math.isfinite(threshold) else math.nan
    failed: list[str] = []
    if not (unknown_eer <= REFERENCE_VALUES["unknown_guardrail"]):
        failed.append("unknown_key")
    if not (revocation >= REFERENCE_VALUES["revocation_guardrail"]):
        failed.append("revocation")
    if cost == "high":
        failed.append("security_cost_high")
    return {
        "config_name": config_name,
        "mask_type": entry["mask_type"],
        "fusion_method": fusion_method,
        "distance_weighting": weighting,
        "stolen_key_eer": float(row["stolen_key_eer"]),
        "unknown_key_eer": unknown_eer,
        "unknown_auc": float(unknown["auc"]),
        "fixed_unknown_far": fixed_far,
        "revocation": revocation,
        "unlinkability_proxy": revocation,
        "average_pairwise_mask_overlap": avg_overlap,
        "union_coverage_ratio": union_ratio,
        "K": int(row["K"]),
        "G": int(row["G"]),
        "storage_multiplier": int(row["K"]),
        "security_cost_level": cost,
        "unknown_guardrail_passed": bool(unknown_eer <= REFERENCE_VALUES["unknown_guardrail"]),
        "revocation_guardrail_passed": bool(revocation >= REFERENCE_VALUES["revocation_guardrail"]),
        "security_guardrails_passed": bool(
            unknown_eer <= REFERENCE_VALUES["unknown_guardrail"]
            and revocation >= REFERENCE_VALUES["revocation_guardrail"]
        ),
        "guardrail_failed_reasons": "|".join(failed),
    }


def evaluate_multimask_security(
    all_eval_rows: list[dict[str, Any]],
    mask_entries: list[dict[str, Any]],
    resources: dict[str, Any],
    quality_rows: list[dict[str, Any]],
    test_pairs: dict[str, Any],
    all_distance_cache: dict[str, Any],
) -> list[dict[str, Any]]:
    by_name = {entry["mask_config_name"]: entry for entry in mask_entries}
    rows = [
        _security_for_row(row, by_name[row["config_name"]], resources["test"], test_pairs, quality_rows, all_distance_cache)
        for row in all_eval_rows
        if row["config_name"] in by_name
    ]
    write_csv(ROOT / "results" / "multimask_security_eval.csv", rows)
    return rows
