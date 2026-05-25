"""Evaluate Week5B groups on DB1 diagnostic splits."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, eer_from_distances, far_frr_balanced, read_csv_dicts, read_json, write_csv


def _load_scores(path) -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv_dicts(path)
    return np.asarray([float(r["distance"]) for r in rows], dtype=np.float64), np.asarray([int(r["label"]) for r in rows], dtype=np.int8)


def run(config: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    rows = []
    c0_eer = float(config.get("c0_db1_final_eer", 0.1241028503))
    for g in registry["groups"]:
        group = g["group"]
        cal_d, cal_y = _load_scores(ROOT / "results" / group / "kost_scores_calibration.csv")
        val_d, val_y = _load_scores(ROOT / "results" / group / "kost_scores_validation.csv")
        fin_d, fin_y = _load_scores(ROOT / "results" / group / "kost_scores_final_test.csv")
        dev_d = np.concatenate([cal_d, val_d])
        dev_y = np.concatenate([cal_y, val_y])
        dev_eer, _ = eer_from_distances(dev_d, dev_y)
        threshold = read_json(ROOT / "results" / group / "kost_threshold.json")["threshold"]
        dev_far, dev_frr, dev_bal = far_frr_balanced(dev_d, dev_y, threshold)
        final_eer, _ = eer_from_distances(fin_d, fin_y)
        final_far, final_frr, final_bal = far_frr_balanced(fin_d, fin_y, threshold)
        rows.append(
            {
                "group": group,
                "dev_eer": dev_eer,
                "dev_far": dev_far,
                "dev_frr": dev_frr,
                "dev_balanced": dev_bal,
                "db1_diag_eer": final_eer,
                "db1_diag_far": final_far,
                "db1_diag_frr": final_frr,
                "db1_diag_balanced": final_bal,
                "improvement_vs_C0": c0_eer - final_eer,
                "train_steps": g["steps"],
                "role": "diagnostic_only_observed_db1",
            }
        )
    write_csv(ROOT / "results/db1_diagnostic_eval_summary.csv", rows, ["group", "dev_eer", "dev_far", "dev_frr", "dev_balanced", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "improvement_vs_C0", "train_steps", "role"])
    return {"rows": rows}
