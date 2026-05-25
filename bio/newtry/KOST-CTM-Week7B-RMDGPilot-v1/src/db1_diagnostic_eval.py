"""Week7B DB1 final diagnostic-only evaluation."""

from __future__ import annotations

from typing import Any

from . import ROOT, eer_from_scores, far_frr_balanced, finite_float, labels_scores, read_csv_dicts, read_json, write_csv


def run(registry: dict[str, Any], anchor: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in registry.get("groups", []):
        name = group["group"]
        if name == "P1_legacy_absolute_anchor_replay":
            rows.append({"group": name, "db1_diag_eer": anchor.get("anchor_db1_diag_eer", ""), "db1_diag_far": "", "db1_diag_frr": "", "db1_diag_balanced": anchor.get("anchor_db1_diag_metric", ""), "diagnostic_only": True, "status": "anchor_official_db1", "notes": "historical anchor; not used for pilot selection"})
            continue
        if group.get("status") in {"skipped_unavailable", "skipped_missing"}:
            rows.append({"group": name, "db1_diag_eer": "", "db1_diag_far": "", "db1_diag_frr": "", "db1_diag_balanced": "", "diagnostic_only": True, "status": group["status"], "notes": group.get("skip_reason", "")})
            continue
        score_path = ROOT / "results" / name / "scores_db1_final_diagnostic.csv"
        threshold_path = ROOT / "results" / name / "threshold.json"
        if not score_path.exists() or not threshold_path.exists():
            rows.append({"group": name, "db1_diag_eer": "", "db1_diag_far": "", "db1_diag_frr": "", "db1_diag_balanced": "", "diagnostic_only": True, "status": "missing_scores", "notes": "diagnostic score file unavailable"})
            continue
        scores, labels = labels_scores(read_csv_dicts(score_path))
        eer, _ = eer_from_scores(scores, labels)
        threshold = finite_float(read_json(threshold_path).get("threshold"))
        far, frr, balanced = far_frr_balanced(scores, labels, threshold)
        rows.append({"group": name, "db1_diag_eer": eer, "db1_diag_far": far, "db1_diag_frr": frr, "db1_diag_balanced": balanced, "diagnostic_only": True, "status": "evaluated", "notes": "DB1 final diagnostic only"})
    write_csv(ROOT / "results/week7b_db1_diagnostic_eval_summary.csv", rows, ["group", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "diagnostic_only", "status", "notes"])
    return rows
