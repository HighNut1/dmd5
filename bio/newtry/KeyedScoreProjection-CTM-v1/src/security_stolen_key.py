from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .g2_component_replay import read_score_table, roc_metrics


def run_stolen_key_eval(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in candidate_names:
        path = RESULTS_DIR / name / "scores_final_test.csv"
        if not path.exists():
            continue
        scores, labels = read_score_table(path, score_col="ksp_score")
        metrics = roc_metrics(scores, labels)
        impostor = scores[labels == 0]
        payload = {
            "candidate": name,
            "stolen_key_EER": float(metrics["EER"]),
            "stolen_key_AUC": float(metrics["AUC"]),
            "FAR_at_EER": float(metrics["FAR_at_EER"]),
            "FRR_at_EER": float(metrics["FRR_at_EER"]),
            "hard_impostor_p1": float(np.percentile(impostor, 1)),
            "hard_impostor_p5": float(np.percentile(impostor, 5)),
            "stolen_key_sub7_pass": bool(float(metrics["EER"]) < 0.070),
            "final_test_used_for_selection": False,
        }
        write_json(RESULTS_DIR / name / "stolen_key_eval.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "security_stolen_key_summary.csv", rows)
    return {"rows": rows}

