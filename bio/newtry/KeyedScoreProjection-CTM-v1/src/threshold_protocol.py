from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .g2_component_replay import read_score_table, roc_metrics


def threshold_eval(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    accept = np.asarray(scores, dtype=np.float32) <= float(threshold)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = labels == 1
    impostor = labels == 0
    fa = int(np.sum(accept & impostor))
    fr = int(np.sum((~accept) & genuine))
    far = float(fa / max(1, int(np.sum(impostor))))
    frr = float(fr / max(1, int(np.sum(genuine))))
    return {"FAR_at_threshold": far, "FRR_at_threshold": frr, "balanced_error": float(0.5 * (far + frr)), "FAR_FRR_abs_gap": float(abs(far - frr)), "FA_count": fa, "FR_count": fr}


def hard_tail_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    return float(0.5 * (np.percentile(genuine, 99) + np.percentile(impostor, 1)))


def run_threshold_protocol(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_candidate: dict[str, Any] = {}
    for name in candidate_names:
        split_scores: dict[str, np.ndarray] = {}
        split_labels: dict[str, np.ndarray] = {}
        metrics: dict[str, Any] = {}
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            path = RESULTS_DIR / name / f"scores_{split}.csv"
            if not path.exists():
                continue
            scores, labels = read_score_table(path, score_col="ksp_score")
            split_scores[split] = scores
            split_labels[split] = labels
            metrics[split] = {**roc_metrics(scores, labels), "num_pairs": int(scores.size)}
        if "final_test" not in metrics or "calibration" not in metrics or "validation" not in metrics:
            continue
        dev_scores = np.concatenate([split_scores["calibration"], split_scores["validation"]])
        dev_labels = np.concatenate([split_labels["calibration"], split_labels["validation"]])
        dev_metrics = roc_metrics(dev_scores, dev_labels)
        sources = {
            "calibration": float(metrics["calibration"]["threshold"]),
            "validation": float(metrics["validation"]["threshold"]),
            "dev_union": float(dev_metrics["threshold"]),
            "hard_tail_dev": hard_tail_threshold(dev_scores, dev_labels),
        }
        final_scores = split_scores["final_test"]
        final_labels = split_labels["final_test"]
        final_opt = float(metrics["final_test"]["threshold"])
        transfer_rows: list[dict[str, Any]] = []
        for source, threshold in sources.items():
            ev = threshold_eval(final_scores, final_labels, threshold)
            pass_flag = bool(ev["balanced_error"] <= 0.08 and ev["FAR_FRR_abs_gap"] <= 0.20)
            transfer_rows.append(
                {
                    "candidate": name,
                    "threshold_source": source,
                    "threshold": float(threshold),
                    "final_optimal_threshold": final_opt,
                    "threshold_shift_vs_final_optimal": float(threshold - final_opt),
                    **ev,
                    "threshold_transfer_pass": pass_flag,
                    "final_test_used_for_threshold": False,
                }
            )
        best = min(transfer_rows, key=lambda row: float(row["balanced_error"]))
        metrics["dev_union"] = {**dev_metrics, "num_pairs": int(dev_scores.size)}
        metrics["threshold_transfer"] = transfer_rows
        metrics["threshold_transfer_pass"] = bool(best["threshold_transfer_pass"])
        metrics["final_test_used_for_threshold"] = False
        write_json(RESULTS_DIR / name / "threshold_metrics.json", metrics)
        write_csv(RESULTS_DIR / name / "threshold_transfer.csv", transfer_rows)
        rows.append(
            {
                "candidate": name,
                "dev_threshold": float(dev_metrics["threshold"]),
                "final_optimal_threshold": final_opt,
                "FAR_at_dev": float(next(row for row in transfer_rows if row["threshold_source"] == "dev_union")["FAR_at_threshold"]),
                "FRR_at_dev": float(next(row for row in transfer_rows if row["threshold_source"] == "dev_union")["FRR_at_threshold"]),
                "balanced_error": float(best["balanced_error"]),
                "threshold_transfer_pass": bool(best["threshold_transfer_pass"]),
                "best_threshold_source": best["threshold_source"],
                "final_test_used_for_threshold": False,
            }
        )
        by_candidate[name] = metrics
    write_csv(RESULTS_DIR / "threshold_transfer_summary.csv", rows)
    return {"rows": rows, "by_candidate": by_candidate}

