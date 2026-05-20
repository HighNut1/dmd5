from __future__ import annotations

from typing import Any

import numpy as np

from build_multimask_templates import ROOT, build_protocol_pairs, distances_for_pairs, get_mask_weights, summarize_distances, write_csv


def _single_distances(source: Any, pairs: dict[str, Any], mask: list[int], weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    g = distances_for_pairs(source.hard_pm1, pairs["genuine_left"], pairs["genuine_right"], mask, weights)
    i = distances_for_pairs(source.hard_pm1, pairs["impostor_left"], pairs["impostor_right"], mask, weights)
    return g, i


def evaluate_single_masks(resources: dict[str, Any], mask_entries: list[dict[str, Any]], quality_rows: list[dict[str, Any]], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train = resources["train"]
    test = resources["test"]
    train_pairs = build_protocol_pairs(train, impostor_sample_per_user=int(config.get("train_impostor_sample_per_user", 512)))
    test_pairs = build_protocol_pairs(test, impostor_sample_per_user=None)
    rows: list[dict[str, Any]] = []
    distance_cache: dict[str, Any] = {}
    for entry in mask_entries:
        if int(entry["K"]) != 1:
            continue
        mask = entry["masks"][0]
        for weighting in ["unweighted", "quality_weighted"]:
            weights = get_mask_weights(mask, quality_rows, weighting)
            train_g, train_i = _single_distances(train, train_pairs, mask, weights)
            test_g, test_i = _single_distances(test, test_pairs, mask, weights)
            train_stats = summarize_distances(train_g, train_i)
            test_stats = summarize_distances(test_g, test_i)
            row = {
                "config_name": entry["mask_config_name"],
                "mask_type": entry["mask_type"],
                "K": 1,
                "G": int(entry["G"]),
                "fusion_method": "single",
                "distance_weighting": weighting,
                "train_eer": float(train_stats["eer"]),
                "test_eer": float(test_stats["eer"]),
                "stolen_key_eer": float(test_stats["eer"]),
                "test_auc": float(test_stats["auc"]),
                "threshold_at_eer": float(test_stats["threshold_at_eer"]),
                "genuine_mean": float(test_stats["genuine_mean"]),
                "genuine_std": float(test_stats["genuine_std"]),
                "impostor_mean": float(test_stats["impostor_mean"]),
                "impostor_std": float(test_stats["impostor_std"]),
                "gap": float(test_stats["gap"]),
                "reconstructed": bool(entry.get("reconstructed", False)),
                "notes": entry.get("notes", ""),
            }
            rows.append(row)
            key = f"{entry['mask_config_name']}::{weighting}::single"
            distance_cache[key] = {
                "test_genuine": test_g,
                "test_impostor": test_i,
                "train_genuine": train_g,
                "train_impostor": train_i,
                "threshold_at_eer": float(test_stats["threshold_at_eer"]),
            }
    write_csv(ROOT / "results" / "single_mask_baseline_eval.csv", rows)
    return rows, {"train_pairs": train_pairs, "test_pairs": test_pairs, "distances": distance_cache}
