"""Build aggregated local-region score tables."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, aggregate_scores, global_selected_score, pair_rows, region_reliability, region_score_matrix, t11, write_csv, write_json
from .prebinary_block_tokens import TOKEN_TYPES


AGGREGATIONS = ("mean", "median", "trimmed_mean_20", "topk_min_25pct", "reliability_weighted", "quorum_50pct", "global_local_hybrid_50_50")


def _scores(token_type: str, aggregation: str, fit_split: str, eval_split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fit_matrix, fit_labels = region_score_matrix(token_type, fit_split, fit_split)
    eval_matrix, eval_labels = region_score_matrix(token_type, fit_split, eval_split)
    rel = region_reliability(fit_matrix, fit_labels)
    region_th = [t11(fit_matrix[:, i], fit_labels) for i in range(fit_matrix.shape[1])]
    fit_global = global_selected_score(fit_split, fit_split)
    eval_global = global_selected_score(fit_split, eval_split)
    scores = aggregate_scores(eval_matrix, aggregation, rel, np.asarray(region_th), eval_global)
    pairs = pair_rows(eval_split)
    rows = []
    for p, score in zip(pairs, scores, strict=True):
        rows.append(
            {
                "pair_id": p["pair_id"],
                "token_type": token_type,
                "aggregation": aggregation,
                "fit_split": fit_split,
                "eval_split": eval_split,
                "label": p["label"],
                "score": float(score),
            }
        )
    meta = {"num_regions": int(fit_matrix.shape[1]), "region_reliability_mean": float(rel.mean()), "region_reliability_max": float(rel.max())}
    return rows, meta


def run() -> dict[str, Any]:
    report: dict[str, Any] = {"score_tables": [], "DB2_accessed": False}
    for token_type in TOKEN_TYPES:
        for aggregation in AGGREGATIONS:
            all_rows = []
            metas = {}
            for fit_split, eval_split in (("calibration", "validation"), ("validation", "calibration"), ("calval", "final_test")):
                rows, meta = _scores(token_type, aggregation, fit_split, eval_split)
                all_rows.extend(rows)
                metas[f"{fit_split}_to_{eval_split}"] = meta
            path = ROOT / f"results/local_region_score_tables/{token_type}__{aggregation}.csv"
            write_csv(path, all_rows, ["pair_id", "token_type", "aggregation", "fit_split", "eval_split", "label", "score"])
            report["score_tables"].append({"token_type": token_type, "aggregation": aggregation, "path": str(path.relative_to(ROOT)), "meta": metas})
    write_json(ROOT / "results/local_region_score_builder_report.json", report)
    return report
