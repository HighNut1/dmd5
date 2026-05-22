from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import KG_CANDIDATES, KOST_V1_RESULTS, RESULTS_DIR, write_csv, write_json
from .correct_key_equivalence import eer_threshold


def _far_frr_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    impostor = scores[labels == 0]
    genuine = scores[labels == 1]
    return float(np.mean(impostor <= threshold)), float(np.mean(genuine > threshold))


def run_threshold_eval() -> dict[str, Any]:
    v1 = pd.read_csv(KOST_V1_RESULTS / "threshold_transfer_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    for candidate, spec in KG_CANDIDATES.items():
        base = spec["base"]
        if spec["dropout"]:
            cal = pd.read_csv(RESULTS_DIR / candidate / "scores_calibration.csv")
            val = pd.read_csv(RESULTS_DIR / candidate / "scores_validation.csv")
            fin = pd.read_csv(RESULTS_DIR / candidate / "scores_final_test.csv")
            dev_scores = np.concatenate([cal["score_correct_key"].to_numpy(float), val["score_correct_key"].to_numpy(float)])
            dev_labels = np.concatenate([cal["label"].to_numpy(int), val["label"].to_numpy(int)])
            _, dev_thr, _, _ = eer_threshold(dev_scores, dev_labels)
            _, final_thr, _, _ = eer_threshold(fin["score_correct_key"].to_numpy(float), fin["label"].to_numpy(int))
            far, frr = _far_frr_at(fin["score_correct_key"].to_numpy(float), fin["label"].to_numpy(int), dev_thr)
            balanced = (far + frr) * 0.5
            source = "dev_union"
        else:
            dev_thr = float(v1.loc[base, "dev_threshold"])
            final_thr = float(v1.loc[base, "final_optimal_threshold"])
            far = float(v1.loc[base, "FAR_at_dev"])
            frr = float(v1.loc[base, "FRR_at_dev"])
            balanced = float(v1.loc[base, "balanced_error"])
            source = str(v1.loc[base, "best_threshold_source"])
        row = {
            "candidate": candidate,
            "base": base,
            "dev_threshold": dev_thr,
            "final_optimal_threshold": final_thr,
            "FAR_at_dev": far,
            "FRR_at_dev": frr,
            "balanced_error": balanced,
            "threshold_transfer_pass": bool(balanced <= 0.08 and far <= 0.30 and frr <= 0.30),
            "best_threshold_source": source,
            "final_test_used_for_threshold": False,
        }
        rows.append(row)
        write_json(RESULTS_DIR / candidate / "threshold_eval.json", row)
    payload = {"rows": rows, "any_threshold_transfer_pass": bool(any(row["threshold_transfer_pass"] for row in rows)), "final_test_used_for_threshold": False}
    write_csv(RESULTS_DIR / "threshold_summary.csv", rows)
    return payload
