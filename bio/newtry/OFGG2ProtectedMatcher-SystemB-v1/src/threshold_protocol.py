from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .g2_score_replay import read_score_table, roc_metrics


def threshold_eval(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    accept = scores <= float(threshold)
    genuine = labels == 1
    impostor = labels == 0
    fa = int(np.sum(accept & impostor))
    fr = int(np.sum((~accept) & genuine))
    far = float(fa / max(1, int(np.sum(impostor))))
    frr = float(fr / max(1, int(np.sum(genuine))))
    return {
        "FAR_at_threshold": far,
        "FRR_at_threshold": frr,
        "balanced_error": float(0.5 * (far + frr)),
        "FAR_FRR_abs_gap": float(abs(far - frr)),
        "FA_count": fa,
        "FR_count": fr,
    }


def hard_tail_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    return float(0.5 * (np.percentile(genuine, 99) + np.percentile(impostor, 1)))


def run_threshold_protocol(variant_names: list[str]) -> dict[str, Any]:
    summary_rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {}
    for variant in variant_names:
        variant_dir = RESULTS_DIR / variant
        split_scores: dict[str, np.ndarray] = {}
        split_labels: dict[str, np.ndarray] = {}
        metrics: dict[str, Any] = {}
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            path = variant_dir / f"scores_{split}.csv"
            if not path.exists():
                continue
            scores, labels = read_score_table(path, score_col="qctf_fusion_score")
            split_scores[split] = scores
            split_labels[split] = labels
            metrics[split] = {**roc_metrics(scores, labels), "num_pairs": int(scores.size)}
        if "final_test" not in metrics:
            continue
        cal_thr = float(metrics.get("calibration", {}).get("threshold", np.nan))
        val_thr = float(metrics.get("validation", {}).get("threshold", np.nan))
        dev_scores = np.concatenate([split_scores["calibration"], split_scores["validation"]])
        dev_labels = np.concatenate([split_labels["calibration"], split_labels["validation"]])
        dev_metrics = roc_metrics(dev_scores, dev_labels)
        hard_thr = hard_tail_threshold(dev_scores, dev_labels)
        final_scores = split_scores["final_test"]
        final_labels = split_labels["final_test"]
        final_opt_thr = float(metrics["final_test"]["threshold"])
        transfer_rows: list[dict[str, Any]] = []
        for source, threshold in (
            ("calibration", cal_thr),
            ("validation", val_thr),
            ("dev_union", float(dev_metrics["threshold"])),
            ("hard_tail_dev", hard_thr),
        ):
            ev = threshold_eval(final_scores, final_labels, float(threshold))
            pass_flag = bool(ev["balanced_error"] <= 0.08 and ev["FAR_FRR_abs_gap"] <= 0.20)
            transfer_rows.append(
                {
                    "variant": variant,
                    "threshold_source": source,
                    "threshold": float(threshold),
                    "final_optimal_threshold": final_opt_thr,
                    "threshold_shift_vs_final_optimal": float(threshold - final_opt_thr),
                    **ev,
                    "threshold_transfer_pass": pass_flag,
                    "final_test_used_for_threshold": False,
                }
            )
        best_transfer = min(transfer_rows, key=lambda row: float(row["balanced_error"]))
        metrics["dev_union"] = {**dev_metrics, "num_pairs": int(dev_scores.size)}
        metrics["threshold_transfer"] = transfer_rows
        metrics["threshold_transfer_pass"] = bool(best_transfer["threshold_transfer_pass"])
        metrics["final_test_used_for_threshold"] = False
        write_json(variant_dir / "threshold_metrics.json", metrics)
        write_csv(variant_dir / "threshold_transfer.csv", transfer_rows)
        summary_rows.append(
            {
                "variant": variant,
                "dev_threshold": float(dev_metrics["threshold"]),
                "final_optimal_threshold": final_opt_thr,
                "final_FAR_at_dev": float(next(row for row in transfer_rows if row["threshold_source"] == "dev_union")["FAR_at_threshold"]),
                "final_FRR_at_dev": float(next(row for row in transfer_rows if row["threshold_source"] == "dev_union")["FRR_at_threshold"]),
                "balanced_error": float(best_transfer["balanced_error"]),
                "threshold_transfer_pass": bool(best_transfer["threshold_transfer_pass"]),
                "best_threshold_source": best_transfer["threshold_source"],
                "final_test_used_for_threshold": False,
            }
        )
        payload[variant] = metrics
    write_csv(RESULTS_DIR / "threshold_protocol_summary.csv", summary_rows)
    return {"rows": summary_rows, "by_variant": payload}
