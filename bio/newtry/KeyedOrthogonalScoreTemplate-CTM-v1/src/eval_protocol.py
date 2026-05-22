from __future__ import annotations

from typing import Any

import numpy as np

from . import EXPECTED_G2_FINAL_EER, H1_FINAL_D4_EER, RESULTS_DIR, write_csv, write_json
from .g2_component_replay import read_score_table, roc_metrics
from .template_spec import candidate_by_name, storage_bits


def distribution(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    return {
        "genuine_mean": float(np.mean(genuine)),
        "genuine_std": float(np.std(genuine)),
        "genuine_p95": float(np.percentile(genuine, 95)),
        "genuine_p99": float(np.percentile(genuine, 99)),
        "impostor_mean": float(np.mean(impostor)),
        "impostor_std": float(np.std(impostor)),
        "impostor_p1": float(np.percentile(impostor, 1)),
        "impostor_p5": float(np.percentile(impostor, 5)),
        "separation_gap": float(np.mean(impostor) - np.mean(genuine)),
    }


def run_eval_protocol(candidate_names: list[str], threshold_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    threshold_by = {row["candidate"]: row for row in (threshold_rows or [])}
    rows: list[dict[str, Any]] = []
    for name in candidate_names:
        final_path = RESULTS_DIR / name / "scores_final_test.csv"
        if not final_path.exists():
            continue
        scores, labels = read_score_table(final_path, score_col="kost_score")
        metrics = roc_metrics(scores, labels)
        allpairs = None
        all_auc = None
        all_path = RESULTS_DIR / name / "scores_final_allpairs.csv"
        if all_path.exists():
            all_scores, all_labels = read_score_table(all_path, score_col="kost_score")
            all_metrics = roc_metrics(all_scores, all_labels)
            allpairs = float(all_metrics["EER"])
            all_auc = float(all_metrics["AUC"])
        candidate = candidate_by_name(name)
        reference_sub7 = bool(float(metrics["EER"]) < 0.070)
        allpairs_guardrail = bool(allpairs is not None and allpairs <= 0.09278)
        is_q = name.startswith(("R2_", "H2_", "H3_", "B"))
        row = {
            "candidate": name,
            "final_EER": float(metrics["EER"]),
            "delta_vs_H1": float(metrics["EER"] - H1_FINAL_D4_EER),
            "delta_vs_oracle": float(metrics["EER"] - EXPECTED_G2_FINAL_EER),
            "allpairs": allpairs,
            "allpairs_AUC": all_auc,
            "AUC": float(metrics["AUC"]),
            "threshold": float(metrics["threshold"]),
            **distribution(scores, labels),
            "storage_bits": storage_bits(candidate),
            "reference_sub7_pass": reference_sub7,
            "allpairs_guardrail_pass": allpairs_guardrail,
            "protected_sub7_pass": bool(is_q and reference_sub7 and allpairs_guardrail),
            "threshold_transfer_pass": bool(threshold_by.get(name, {}).get("threshold_transfer_pass", False)),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
    write_csv(RESULTS_DIR / "kost_eval_summary.csv", rows)
    write_json(RESULTS_DIR / "kost_eval_summary.json", {"rows": rows, "final_test_used_for_selection": False})
    return {"rows": rows}
