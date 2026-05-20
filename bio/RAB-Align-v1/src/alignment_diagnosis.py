from __future__ import annotations

from typing import Any

import numpy as np

from .fa_fr_analysis import movement, score_summary
from .load_pair_scores import rows_to_arrays
from .nested_cv_eval import outer_folds
from .reporting import BASELINE_EER, ROOT, write_csv


def _fusion(region: np.ndarray, global_scores: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    return (float(alpha) * global_scores + (1.0 - float(alpha)) * region).astype(np.float32)


def run_alignment_diagnosis(rows: list[dict[str, Any]], variants: dict[str, dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    arr = rows_to_arrays(rows)
    labels = arr["labels"]
    global_scores = arr["global"]
    base_pred = arr["base_pred"]
    diag_rows: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    folds = outer_folds(rows, seed=int(config.get("split_seed", 20260519)), n_folds=5)
    for variant, payload in variants.items():
        scores = payload["scores"].astype(np.float32)
        genuine_mask = labels == 1
        block_errors: list[np.ndarray] = []
        for block in range(scores.shape[1]):
            stats = score_summary(labels, scores[:, block])
            move = movement(labels, base_pred, scores[:, block], float(stats["threshold"]))
            diag_rows.append(
                {
                    "variant": variant,
                    "block_id": block,
                    "block_i_eer": stats["eer"],
                    "block_i_auc": stats["auc"],
                    "block_i_genuine_mean": stats["genuine_mean"],
                    "block_i_impostor_mean": stats["impostor_mean"],
                    "block_i_gap": stats["gap"],
                    "overlap_proxy": float((move["new_FA_count"] + move["new_FR_count"]) / max(1, move["candidate_FA_count"] + move["candidate_FR_count"])),
                    **move,
                }
            )
            pred = scores[:, block] <= float(stats["threshold"])
            block_errors.append(((labels == 0) & pred) | ((labels == 1) & ~pred))
            fold_eers: list[float] = []
            fold_wins = 0
            fold_net: list[int] = []
            for fold in folds:
                idx = fold["outer_test_idx"]
                fused = _fusion(scores[idx, block], global_scores[idx], alpha=0.5)
                fstats = score_summary(labels[idx], fused, compute_auc=False)
                fold_eers.append(float(fstats["eer"]))
                fold_wins += int(float(fstats["eer"]) < BASELINE_EER)
                fmove = movement(labels[idx], base_pred[idx], fused, float(fstats["threshold"]))
                fold_net.append(int(fmove["net_error_change"]))
            stability_rows.append(
                {
                    "variant": variant,
                    "block_id": block,
                    "fold_mean_eer": float(np.mean(fold_eers)),
                    "fold_std_eer": float(np.std(fold_eers)),
                    "fold_win_count": int(fold_wins),
                    "fold_mean_net_error_change": float(np.mean(fold_net)),
                    "fold_consistency_score": float(fold_wins / 5.0 - np.std(fold_eers)),
                }
            )
        if scores.shape[1] > 0:
            genuine_scores = scores[genuine_mask]
            ranks = np.argsort(np.argsort(genuine_scores, axis=1), axis=1).astype(np.float32) if genuine_scores.size else np.zeros((0, scores.shape[1]), dtype=np.float32)
            corr = np.corrcoef(genuine_scores.T) if genuine_scores.shape[0] > 1 else np.eye(scores.shape[1])
            mean_corr = float(np.nanmean(corr[np.triu_indices(scores.shape[1], k=1)])) if scores.shape[1] > 1 else 1.0
            for block in range(scores.shape[1]):
                drift_rows.append(
                    {
                        "variant": variant,
                        "block_id": block,
                        "same_finger_cross_impression_block_score_variance": float(np.var(genuine_scores[:, block])) if genuine_scores.size else float("nan"),
                        "same_finger_block_rank_std": float(np.std(ranks[:, block])) if ranks.size else float("nan"),
                        "region_score_correlation_across_impressions_mean": mean_corr,
                    }
                )
        max_blocks = min(scores.shape[1], int(config.get("diagnosis", {}).get("max_overlap_regions", 96)))
        for i in range(max_blocks):
            row: dict[str, Any] = {"variant": variant, "block_id": i}
            for j in range(max_blocks):
                row[f"block_{j}"] = float(np.sum(block_errors[i] & block_errors[j]) / max(1, np.sum(block_errors[i] | block_errors[j])))
            overlap_rows.append(row)
    write_csv(ROOT / "results" / "alignment_diagnosis.csv", diag_rows)
    write_csv(ROOT / "results" / "block_semantic_drift.csv", drift_rows)
    write_csv(ROOT / "results" / "block_stability_by_variant.csv", stability_rows)
    write_csv(ROOT / "results" / "region_error_overlap_by_variant.csv", overlap_rows)
    return {"diagnosis": diag_rows, "drift": drift_rows, "stability": stability_rows}

