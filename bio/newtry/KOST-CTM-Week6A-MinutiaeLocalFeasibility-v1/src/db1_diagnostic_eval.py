"""DB1 final diagnostic evaluation for Week6A scores."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, eer_from_scores, far_frr_balanced, labels_scores, read_csv_dicts, write_csv
from .local_score_builder import LOCAL_SCORE_NAMES


def run(config: dict[str, Any], dev_rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    final_rows = read_csv_dicts(ROOT / "local_scores/local_scores_final_diagnostic.csv")
    dev_lookup = {r["score_name"]: r for r in (dev_rows or read_csv_dicts(ROOT / "results/week6a_dev_eval_summary.csv"))}
    names = [n for n in LOCAL_SCORE_NAMES + ["global_KOST"] if final_rows and n in final_rows[0]]

    baseline_eer = math.nan
    if "global_KOST" in names:
        gs, gl = labels_scores(final_rows, "global_KOST")
        baseline_eer, _ = eer_from_scores(gs, gl)

    out: list[dict[str, Any]] = []
    for score in names:
        scores, labels = labels_scores(final_rows, score)
        eer, _ = eer_from_scores(scores, labels)
        threshold = float(dev_lookup.get(score, {}).get("dev_threshold", math.nan))
        far, frr, bal = far_frr_balanced(scores, labels, threshold)
        out.append(
            {
                "score_name": score,
                "db1_diag_eer": eer,
                "db1_diag_far": far,
                "db1_diag_frr": frr,
                "db1_diag_balanced": bal,
                "improvement_vs_global_KOST": baseline_eer - eer if math.isfinite(baseline_eer) and math.isfinite(eer) else math.nan,
                "dev_threshold_used": threshold,
                "num_valid_pairs": int(len(scores)),
                "diagnostic_only": True,
            }
        )
    fieldnames = [
        "score_name",
        "db1_diag_eer",
        "db1_diag_far",
        "db1_diag_frr",
        "db1_diag_balanced",
        "improvement_vs_global_KOST",
        "dev_threshold_used",
        "num_valid_pairs",
        "diagnostic_only",
    ]
    write_csv(ROOT / "results/week6a_db1_diagnostic_eval_summary.csv", out, fieldnames)
    return out

