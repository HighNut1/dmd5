from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from .fa_fr_analysis import movement, roc_eer_auc, score_summary
from .load_pair_scores import rows_to_arrays
from .nested_cv_protocol import outer_folds
from .reporting import BASELINE_EER, ROOT, write_csv, write_json


def _block_threshold_and_movement(arr: dict[str, np.ndarray], block: int) -> dict[str, Any]:
    labels = arr["labels"]
    score = arr["blocks"][:, block]
    summary = score_summary(labels, score)
    return {**summary, **movement(labels, arr["base_pred"], score, float(summary["threshold"]))}


def _fusion_score(arr: dict[str, np.ndarray], blocks: list[int], alpha: float = 0.5) -> np.ndarray:
    region = arr["blocks"][:, np.asarray(blocks, dtype=np.int64)].mean(axis=1)
    return (float(alpha) * arr["global"] + (1.0 - float(alpha)) * region).astype(np.float32)


def stable_stats(rows: list[dict[str, Any]], seed: int = 20260519) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    arr = rows_to_arrays(rows)
    fold_rows = outer_folds(rows, seed=seed)
    per_block_folds: dict[int, list[dict[str, Any]]] = {i: [] for i in range(16)}
    full_rows: list[dict[str, Any]] = []
    for block in range(16):
        full = _block_threshold_and_movement(arr, block)
        full_rows.append(
            {
                "block_id": block,
                "block_i_single_eer": full["eer"],
                "block_i_auc": full["auc"],
                "block_i_genuine_mean": full["genuine_mean"],
                "block_i_impostor_mean": full["impostor_mean"],
                "block_i_gap": full["gap"],
                "overlap_proxy": float((full["new_FA_count"] + full["new_FR_count"]) / max(1, full["candidate_FA_count"] + full["candidate_FR_count"])),
                "corrected_FA_count": full["corrected_FA_count"],
                "corrected_FR_count": full["corrected_FR_count"],
                "new_FA_count": full["new_FA_count"],
                "new_FR_count": full["new_FR_count"],
                "net_error_change": full["net_error_change"],
                "new_FA_minus_corrected_FA": full["new_FA_minus_corrected_FA"],
            }
        )
    for fold in fold_rows:
        farr = rows_to_arrays(fold["outer_test_rows"])
        for block in range(16):
            block_score = farr["blocks"][:, block]
            block_summary = score_summary(farr["labels"], block_score)
            fusion_score = _fusion_score(farr, [block], alpha=0.5)
            fusion_summary = score_summary(farr["labels"], fusion_score)
            move = movement(farr["labels"], farr["base_pred"], fusion_score, float(fusion_summary["threshold"]))
            per_block_folds[block].append(
                {
                    "fold_id": fold["fold_id"],
                    "block_eer": block_summary["eer"],
                    "fusion_eer": fusion_summary["eer"],
                    "fusion_win": bool(fusion_summary["eer"] < BASELINE_EER),
                    "net_error_change": move["net_error_change"],
                    "corrected_FA_count": move["corrected_FA_count"],
                    "new_FA_count": move["new_FA_count"],
                }
            )
    for row in full_rows:
        block = int(row["block_id"])
        folds = per_block_folds[block]
        fusion_eers = np.asarray([float(x["fusion_eer"]) for x in folds], dtype=np.float32)
        net = np.asarray([float(x["net_error_change"]) for x in folds], dtype=np.float32)
        win_count = int(sum(1 for x in folds if x["fusion_win"]))
        row.update(
            {
                "fold_win_count": win_count,
                "fold_mean_eer": float(np.mean(fusion_eers)),
                "fold_std_eer": float(np.std(fusion_eers)),
                "fold_mean_net_error_change": float(np.mean(net)),
                "fold_consistency_score": float(win_count / 5.0 - np.std(fusion_eers)),
            }
        )
    return full_rows, per_block_folds


def matrices(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    arr = rows_to_arrays(rows)
    labels = arr["labels"]
    errors: list[np.ndarray] = []
    for block in range(16):
        score = arr["blocks"][:, block]
        s = score_summary(labels, score)
        pred = score <= float(s["threshold"])
        errors.append(((labels == 0) & pred) | ((labels == 1) & ~pred))
    overlap_rows: list[dict[str, Any]] = []
    for i in range(16):
        row: dict[str, Any] = {"block_id": i}
        for j in range(16):
            row[f"block_{j}"] = float(np.sum(errors[i] & errors[j]) / max(1, np.sum(errors[i] | errors[j])))
        overlap_rows.append(row)
    corr = np.corrcoef(arr["blocks"].T)
    corr_rows = []
    for i in range(16):
        row = {"block_id": i}
        for j in range(16):
            row[f"block_{j}"] = float(corr[i, j])
        corr_rows.append(row)
    return overlap_rows, corr_rows


def stable_subsets(rows: list[dict[str, Any]], block_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    arr = rows_to_arrays(rows)
    order = [int(r["block_id"]) for r in sorted(block_rows, key=lambda r: (-float(r["fold_consistency_score"]), float(r["fold_mean_eer"]), int(r["new_FA_minus_corrected_FA"])))]
    candidates: set[tuple[int, ...]] = set()
    for block in range(16):
        candidates.add((block,))
    for size in [2, 3]:
        for combo in itertools.combinations(order[:8], size):
            candidates.add(tuple(sorted(combo)))
    candidates.update({(7,), tuple(sorted((7, 3))), tuple(sorted((7, 5))), tuple(sorted((3, 5, 7))), tuple(sorted((3, 7, 11)))})
    rows_out: list[dict[str, Any]] = []
    for combo in sorted(candidates, key=lambda x: (len(x), x)):
        best_alpha = None
        best_summary = None
        for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
            score = _fusion_score(arr, list(combo), alpha)
            summary = score_summary(arr["labels"], score)
            if best_summary is None or summary["eer"] < best_summary["eer"]:
                best_summary = summary
                best_alpha = alpha
        assert best_summary is not None
        move = movement(arr["labels"], arr["base_pred"], _fusion_score(arr, list(combo), float(best_alpha)), float(best_summary["threshold"]))
        rows_out.append(
            {
                "regions": "|".join(map(str, combo)),
                "subset_size": len(combo),
                "best_alpha": best_alpha,
                "full_eer": best_summary["eer"],
                "full_auc": best_summary["auc"],
                "corrected_FA_count": move["corrected_FA_count"],
                "new_FA_count": move["new_FA_count"],
                "net_error_change": move["net_error_change"],
                "stable_subset_score": float((BASELINE_EER - best_summary["eer"]) + 0.0005 * (move["corrected_FA_count"] - move["new_FA_count"]) - 0.001 * len(combo)),
            }
        )
    return sorted(rows_out, key=lambda r: (-float(r["stable_subset_score"]), float(r["full_eer"])))


def run_stable_region_mining(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("split_seed", 20260519))
    block_rows, per_block_folds = stable_stats(rows, seed)
    overlap_rows, corr_rows = matrices(rows)
    subset_rows = stable_subsets(rows, block_rows)
    write_csv(ROOT / "results" / "stable_region_scores.csv", block_rows)
    write_csv(ROOT / "results" / "region_error_overlap_matrix.csv", overlap_rows)
    write_csv(ROOT / "results" / "region_score_correlation_matrix.csv", corr_rows)
    write_csv(ROOT / "results" / "stable_region_subsets.csv", subset_rows)
    block7 = next(row for row in block_rows if int(row["block_id"]) == 7)
    block7_folds = per_block_folds[7]
    bad_new_fa_blocks = [
        int(row["block_id"])
        for row in block_rows
        if int(row["new_FA_count"]) > int(row["corrected_FA_count"]) + 10
    ]
    report = {
        "block7_stable": bool(int(block7["fold_win_count"]) >= 3 and float(block7["fold_std_eer"]) < 0.02),
        "block7_fold_win_count": int(block7["fold_win_count"]),
        "block7_fold_mean_eer": block7["fold_mean_eer"],
        "block7_fold_std_eer": block7["fold_std_eer"],
        "block7_full_single_eer": block7["block_i_single_eer"],
        "block7_corrected_FA_count": block7["corrected_FA_count"],
        "block7_new_FA_count": block7["new_FA_count"],
        "block7_folds": block7_folds,
        "best_stable_regions": [int(x) for x in str(subset_rows[0]["regions"]).split("|") if x != ""] if subset_rows else [],
        "top_stable_subsets": subset_rows[:10],
        "blocks_with_large_new_FA_risk": bad_new_fa_blocks,
        "answer_block7_majority_positive": bool(int(block7["fold_win_count"]) >= 3),
        "answer_more_stable_than_block7": subset_rows[0]["regions"] != "7" if subset_rows else False,
    }
    write_json(ROOT / "results" / "block7_stability_report.json", report)
    return {"block_rows": block_rows, "subset_rows": subset_rows, "block7": report}
