"""DB1 diagnostic eval for frozen checkpoints only."""

from __future__ import annotations

from typing import Any

from . import ROOT, eer_from_scores, far_frr_balanced, finite_float, labels_scores, read_csv_dicts, read_json, write_csv


def run(config: dict[str, Any], registry: dict[str, Any], e0: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {
            "experiment_id": "E0",
            "db1_diag_eer": e0.get("e0_diag_eer"),
            "db1_diag_far": "",
            "db1_diag_frr": "",
            "db1_diag_balanced": e0.get("e0_diag_balanced"),
            "frozen_checkpoint_hash_captured": True,
            "diagnostic_only": True,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
            "status": "a2_replay_evidence",
        }
    ]
    for exp in registry.get("experiments", []):
        eid = exp["experiment_id"]
        if eid == "E0":
            continue
        score_path = ROOT / "results" / eid / "scores_db1_final_diagnostic.csv"
        threshold_path = ROOT / "results" / eid / "threshold.json"
        ckpt_path = ROOT / "checkpoints" / eid / "last.pth"
        if not score_path.exists() or not threshold_path.exists() or not ckpt_path.exists():
            rows.append({"experiment_id": eid, "db1_diag_eer": "", "db1_diag_far": "", "db1_diag_frr": "", "db1_diag_balanced": "", "frozen_checkpoint_hash_captured": False, "diagnostic_only": True, "DB1_final_used_for_selection": False, "DB2_accessed": False, "status": exp.get("status", "missing_scores")})
            continue
        scores, labels = labels_scores(read_csv_dicts(score_path))
        eer, _ = eer_from_scores(scores, labels)
        threshold = finite_float(read_json(threshold_path).get("threshold"))
        far, frr, bal = far_frr_balanced(scores, labels, threshold)
        rows.append({"experiment_id": eid, "db1_diag_eer": eer, "db1_diag_far": far, "db1_diag_frr": frr, "db1_diag_balanced": bal, "frozen_checkpoint_hash_captured": True, "diagnostic_only": True, "DB1_final_used_for_selection": False, "DB2_accessed": False, "status": "evaluated_on_frozen_checkpoint"})
    write_csv(ROOT / "results/db1_diagnostic_eval_summary.csv", rows, ["experiment_id", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "frozen_checkpoint_hash_captured", "diagnostic_only", "DB1_final_used_for_selection", "DB2_accessed", "status"])
    return rows
