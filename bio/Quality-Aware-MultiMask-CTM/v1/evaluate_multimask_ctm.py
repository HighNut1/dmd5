from __future__ import annotations

from typing import Any

import numpy as np

from build_multimask_templates import ROOT, build_protocol_pairs, distances_for_pairs, get_mask_weights, write_csv
from score_fusion import evaluate_fusion, fusion_methods_for_K


def _distance_matrix(source: Any, pairs: dict[str, Any], masks: list[list[int]], quality_rows: list[dict[str, Any]], weighting: str) -> tuple[np.ndarray, np.ndarray]:
    genuine_cols: list[np.ndarray] = []
    impostor_cols: list[np.ndarray] = []
    for mask in masks:
        weights = get_mask_weights(mask, quality_rows, weighting)
        genuine_cols.append(distances_for_pairs(source.hard_pm1, pairs["genuine_left"], pairs["genuine_right"], mask, weights))
        impostor_cols.append(distances_for_pairs(source.hard_pm1, pairs["impostor_left"], pairs["impostor_right"], mask, weights))
    return np.stack(genuine_cols, axis=1), np.stack(impostor_cols, axis=1)


def evaluate_multimask_ctm(resources: dict[str, Any], mask_entries: list[dict[str, Any]], quality_rows: list[dict[str, Any]], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train = resources["train"]
    test = resources["test"]
    train_pairs = build_protocol_pairs(train, impostor_sample_per_user=int(config.get("train_impostor_sample_per_user", 512)))
    test_pairs = build_protocol_pairs(test, impostor_sample_per_user=None)
    rows: list[dict[str, Any]] = []
    fusion_rows: list[dict[str, Any]] = []
    cache: dict[str, Any] = {}
    for entry in mask_entries:
        if int(entry["K"]) <= 1:
            continue
        masks = entry["masks"]
        for weighting in ["unweighted", "quality_weighted"]:
            train_gm, train_im = _distance_matrix(train, train_pairs, masks, quality_rows, weighting)
            test_gm, test_im = _distance_matrix(test, test_pairs, masks, quality_rows, weighting)
            for method in fusion_methods_for_K(int(entry["K"])):
                row, weights, test_g, test_i = evaluate_fusion(
                    entry["mask_config_name"],
                    int(entry["K"]),
                    int(entry["G"]),
                    method,
                    weighting,
                    train_gm,
                    train_im,
                    test_gm,
                    test_im,
                )
                row.update({"mask_type": entry["mask_type"], "lambda_div": entry.get("lambda_div"), "seed": entry.get("seed")})
                rows.append({**row, "stolen_key_eer": row["test_eer"]})
                fusion_rows.append(row)
                key = f"{entry['mask_config_name']}::{weighting}::{method}"
                cache[key] = {
                    "fusion_weights": weights,
                    "test_genuine": test_g,
                    "test_impostor": test_i,
                    "threshold_at_eer": float(row["threshold_at_eer"]),
                    "train_genuine_matrix": train_gm,
                    "train_impostor_matrix": train_im,
                }
    write_csv(ROOT / "results" / "multimask_ctm_eval.csv", rows)
    write_csv(ROOT / "results" / "fusion_method_comparison.csv", fusion_rows)
    return rows, {"train_pairs": train_pairs, "test_pairs": test_pairs, "distances": cache}
