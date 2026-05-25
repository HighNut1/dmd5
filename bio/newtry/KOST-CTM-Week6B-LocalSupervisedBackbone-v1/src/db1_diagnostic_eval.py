"""DB1 final diagnostic evaluation for Week6B."""

from __future__ import annotations

import json
from typing import Any

from . import ROOT, eer_from_scores, far_frr_balanced, labels_scores, read_csv_dicts, write_csv
from .candidate_registry import CANDIDATES


def run(config: dict[str, Any], dev_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    c0 = float(config.get("selection", {}).get("baseline_db1_diag_eer", 0.12410285027472528))
    dev_lookup = {r["candidate"]: r for r in dev_rows}
    rows: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        name = candidate["name"]
        final = read_csv_dicts(ROOT / "results" / name / "kost_scores_final_diagnostic.csv")
        scores, labels = labels_scores(final)
        eer, _ = eer_from_scores(scores, labels)
        threshold = float(dev_lookup[name]["dev_threshold"])
        far, frr, bal = far_frr_balanced(scores, labels, threshold)
        rows.append(
            {
                "candidate": name,
                "db1_diag_eer": eer,
                "db1_diag_far": far,
                "db1_diag_frr": frr,
                "db1_diag_balanced": bal,
                "improvement_vs_C0": c0 - eer,
                "diagnostic_only": True,
                "DB1_final_used_for_selection": False,
            }
        )
    write_csv(
        ROOT / "results/week6b_db1_diagnostic_eval_summary.csv",
        rows,
        ["candidate", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "improvement_vs_C0", "diagnostic_only", "DB1_final_used_for_selection"],
    )
    return rows

