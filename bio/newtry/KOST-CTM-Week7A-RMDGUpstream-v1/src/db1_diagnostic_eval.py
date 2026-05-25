"""DB1 final diagnostic-only evaluation for Week7A."""

from __future__ import annotations

from typing import Any

from . import ROOT, eer_from_scores, far_frr_balanced, finite_float, labels_scores, read_csv_dicts, read_json, write_csv


def run(registry: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in registry.get("groups", []):
        name = group["group"]
        if group.get("status") == "skipped_unavailable":
            rows.append(
                {
                    "group": name,
                    "db1_diag_eer": "",
                    "db1_diag_far": "",
                    "db1_diag_frr": "",
                    "db1_diag_balanced": "",
                    "diagnostic_only": True,
                    "status": "skipped_unavailable",
                    "notes": group.get("skip_reason", ""),
                }
            )
            continue
        score_path = ROOT / "results" / name / "scores_db1_final_diagnostic.csv"
        threshold_path = ROOT / "results" / name / "threshold.json"
        if not score_path.exists() or not threshold_path.exists():
            rows.append(
                {
                    "group": name,
                    "db1_diag_eer": "",
                    "db1_diag_far": "",
                    "db1_diag_frr": "",
                    "db1_diag_balanced": "",
                    "diagnostic_only": True,
                    "status": "missing_scores",
                    "notes": "DB1 final diagnostic score file unavailable",
                }
            )
            continue
        scores, labels = labels_scores(read_csv_dicts(score_path))
        eer, _ = eer_from_scores(scores, labels)
        threshold = finite_float(read_json(threshold_path).get("threshold"))
        far, frr, balanced = far_frr_balanced(scores, labels, threshold)
        rows.append(
            {
                "group": name,
                "db1_diag_eer": eer,
                "db1_diag_far": far,
                "db1_diag_frr": frr,
                "db1_diag_balanced": balanced,
                "diagnostic_only": True,
                "status": "evaluated",
                "notes": "DB1 final used only after dev selection path",
            }
        )
    write_csv(
        ROOT / "results/week7a_db1_diagnostic_eval_summary.csv",
        rows,
        ["group", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "diagnostic_only", "status", "notes"],
    )
    return rows
