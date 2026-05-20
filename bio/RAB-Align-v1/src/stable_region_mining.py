from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from .fa_fr_analysis import movement, score_summary
from .reporting import BASELINE_EER


def rank_regions(labels: np.ndarray, base_pred: np.ndarray, global_scores: np.ndarray, region_scores: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(region_scores.shape[1]):
        scores = region_scores[:, idx]
        stats = score_summary(labels, scores, compute_auc=False)
        fused = 0.5 * global_scores + 0.5 * scores
        fused_stats = score_summary(labels, fused, compute_auc=False)
        move = movement(labels, base_pred, fused, float(fused_stats["threshold"]))
        rows.append(
            {
                "region_id": idx,
                "region_eer": stats["eer"],
                "fusion_eer": fused_stats["eer"],
                "corrected_FA_count": move["corrected_FA_count"],
                "new_FA_count": move["new_FA_count"],
                "net_error_change": move["net_error_change"],
                "rank_score": float((BASELINE_EER - fused_stats["eer"]) + 0.0005 * (move["corrected_FA_count"] - move["new_FA_count"])),
            }
        )
    return sorted(rows, key=lambda r: (-float(r["rank_score"]), float(r["fusion_eer"]), int(r["region_id"])))


def candidate_region_sets(labels: np.ndarray, base_pred: np.ndarray, global_scores: np.ndarray, region_scores: np.ndarray, max_subset: int = 3) -> list[tuple[int, ...]]:
    ranked = rank_regions(labels, base_pred, global_scores, region_scores)
    top = [int(r["region_id"]) for r in ranked[: min(6, len(ranked))]]
    candidates: set[tuple[int, ...]] = {(i,) for i in range(region_scores.shape[1])}
    for size in range(2, int(max_subset) + 1):
        for combo in itertools.combinations(top, size):
            candidates.add(tuple(sorted(combo)))
    return sorted(candidates, key=lambda c: (len(c), c))

