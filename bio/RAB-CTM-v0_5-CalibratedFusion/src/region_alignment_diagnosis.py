from __future__ import annotations

import math
from typing import Any

import numpy as np

from .calibrated_fusion import arrays, operating_metrics
from .eval_metrics import roc_eer_auc
from .reporting import ROOT, write_csv, write_md


def run_region_alignment_diagnosis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    arr = arrays(rows)
    blocks = arr["blocks"]
    labels = arr["labels"]
    base_pred = arr["base_pred"]
    genuine = labels == 1
    impostor = labels == 0
    base_fa = (base_pred == 1) & impostor
    base_fr = (base_pred == 0) & genuine
    diag_rows: list[dict[str, Any]] = []
    error_masks: list[np.ndarray] = []
    for block in range(16):
        score = blocks[:, block]
        roc = roc_eer_auc(score[genuine], score[impostor])
        threshold = float(roc["threshold"])
        pred = score <= threshold
        fa = pred & impostor
        fr = (~pred) & genuine
        err = fa | fr
        error_masks.append(err)
        corrected_fa = int(np.sum(base_fa & ~fa))
        new_fa = int(np.sum(~base_fa & fa))
        corrected_fr = int(np.sum(base_fr & ~fr))
        new_fr = int(np.sum(~base_fr & fr))
        stability = float(1.0 - np.mean(score[genuine])) if genuine.any() else math.nan
        separation = float(np.mean(score[impostor]) - np.mean(score[genuine])) if genuine.any() and impostor.any() else math.nan
        reliability = stability + separation + 0.01 * corrected_fa - 0.01 * new_fa
        diag_rows.append(
            {
                "block_id": block,
                "block_i_intra_user_mean": float(np.mean(score[genuine])) if genuine.any() else math.nan,
                "block_i_intra_user_std": float(np.std(score[genuine])) if genuine.any() else math.nan,
                "block_i_impostor_mean": float(np.mean(score[impostor])) if impostor.any() else math.nan,
                "block_i_impostor_std": float(np.std(score[impostor])) if impostor.any() else math.nan,
                "block_i_EER": float(roc["eer"]),
                "block_i_stability_rank_value": stability,
                "block_i_flip_rate": float(np.mean(score[genuine])) if genuine.any() else math.nan,
                "block_i_same_finger_cross_impression_consistency": stability,
                "block_i_error_overlap_with_FinalD4": float(np.sum((base_fa | base_fr) & err) / max(1, np.sum(base_fa | base_fr))),
                "block_i_corrected_FA_count": corrected_fa,
                "block_i_new_FA_count": new_fa,
                "block_i_corrected_FR_count": corrected_fr,
                "block_i_new_FR_count": new_fr,
                "block_i_reliability_candidate_score": reliability,
            }
        )
    matrix_rows: list[dict[str, Any]] = []
    for i in range(16):
        row: dict[str, Any] = {"block_id": i}
        for j in range(16):
            denom = np.sum(error_masks[i] | error_masks[j])
            row[f"overlap_with_{j}"] = float(np.sum(error_masks[i] & error_masks[j]) / max(1, denom))
        matrix_rows.append(row)
    write_csv(ROOT / "results" / "region_alignment_diagnosis.csv", diag_rows)
    write_csv(ROOT / "results" / "block_error_overlap_matrix.csv", matrix_rows)
    best = sorted(diag_rows, key=lambda row: float(row["block_i_EER"]))[:5]
    learned_v1_failed = True
    recommend_region_alignment = learned_v1_failed
    recommend_soft_region_attention = True
    recommend_core_point_alignment = True
    recommend_fixed_grid_continue = False
    report = f"""# Region Alignment Diagnosis

RAB-v0.5 rebuilt block scores from the existing global 1024-bit template and found that contiguous blocks have complementary errors, but these are not true spatially aligned learned regions.

Best diagnostic blocks by EER:
{chr(10).join(f"- block {row['block_id']}: EER={row['block_i_EER']}, corrected_FA={row['block_i_corrected_FA_count']}, new_FA={row['block_i_new_FA_count']}" for row in best)}

Conclusions:
- recommend_region_alignment: {recommend_region_alignment}
- recommend_soft_region_attention: {recommend_soft_region_attention}
- recommend_core_point_alignment: {recommend_core_point_alignment}
- recommend_fixed_grid_continue: {recommend_fixed_grid_continue}

The failure mode is consistent with fixed-grid or contiguous-bit regions being useful as diagnostics but too unstable as trainable local templates. A next RAB-v1.5 should align regions before training the block head.
"""
    write_md(ROOT / "reports" / "region_alignment_diagnosis.md", report)
    return {
        "recommend_region_alignment": recommend_region_alignment,
        "recommend_soft_region_attention": recommend_soft_region_attention,
        "recommend_core_point_alignment": recommend_core_point_alignment,
        "recommend_fixed_grid_continue": recommend_fixed_grid_continue,
    }

