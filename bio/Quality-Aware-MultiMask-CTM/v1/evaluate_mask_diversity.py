from __future__ import annotations

from typing import Any

import numpy as np

from build_multimask_templates import ROOT, pairwise_mask_overlap, security_cost_level, write_csv


def evaluate_mask_diversity(mask_entries: list[dict[str, Any]], quality_rows: list[dict[str, Any]], num_bits: int = 1024) -> list[dict[str, Any]]:
    q = np.asarray([float(row["quality_score"]) for row in quality_rows], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for entry in mask_entries:
        masks = entry["masks"]
        overlaps = pairwise_mask_overlap(masks)
        union = set()
        mean_qs: list[float] = []
        for mask in masks:
            idx = np.asarray(mask, dtype=np.int64)
            union.update(int(i) for i in idx.tolist())
            mean_qs.append(float(np.nanmean(q[idx])))
        avg = float(np.mean(overlaps)) if overlaps else 0.0
        union_ratio = float(len(union)) / float(num_bits)
        rows.append(
            {
                "mask_config_name": entry["mask_config_name"],
                "mask_type": entry["mask_type"],
                "K": int(entry["K"]),
                "G": int(entry["G"]),
                "average_pairwise_mask_overlap": avg,
                "max_pairwise_mask_overlap": float(np.max(overlaps)) if overlaps else 0.0,
                "min_pairwise_mask_overlap": float(np.min(overlaps)) if overlaps else 0.0,
                "union_bit_count": int(len(union)),
                "union_coverage_ratio": union_ratio,
                "mean_quality_score_per_mask": float(np.mean(mean_qs)),
                "std_quality_score_per_mask": float(np.std(mean_qs)),
                "min_quality_score_per_mask": float(np.min(mean_qs)),
                "mask_security_cost_level": security_cost_level(int(entry["K"]), union_ratio, avg),
            }
        )
    write_csv(ROOT / "results" / "mask_diversity_eval.csv", rows)
    return rows
