from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from .weighted_distance import load_score_file


def roc_metrics_from_distances(distances: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    if distances.size == 0 or np.unique(labels).size < 2:
        return {"EER": None, "AUC": None, "threshold": None, "FAR_at_EER": None, "FRR_at_EER": None}
    scores = -distances
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        "EER": float(fpr[idx]),
        "AUC": float(auc(fpr, tpr)),
        "threshold": float(-thresholds[idx]),
        "FAR_at_EER": float(fpr[idx]),
        "FRR_at_EER": float(fnr[idx]),
    }


def eval_at_threshold(distances: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    pred_genuine = distances <= float(threshold)
    genuine = labels == 1
    impostor = labels == 0
    fa = int(np.sum(pred_genuine & impostor))
    fr = int(np.sum((~pred_genuine) & genuine))
    return {
        "FAR_at_threshold": float(fa / max(1, int(np.sum(impostor)))),
        "FRR_at_threshold": float(fr / max(1, int(np.sum(genuine)))),
        "FA_count": fa,
        "FR_count": fr,
        "total_errors_at_threshold": int(fa + fr),
    }


def distribution_summary(distances: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = distances[labels == 1]
    impostor = distances[labels == 0]
    out = {
        "genuine_mean": float(np.mean(genuine)) if genuine.size else None,
        "genuine_std": float(np.std(genuine)) if genuine.size else None,
        "impostor_mean": float(np.mean(impostor)) if impostor.size else None,
        "impostor_std": float(np.std(impostor)) if impostor.size else None,
        "gap": float(np.mean(impostor) - np.mean(genuine)) if genuine.size and impostor.size else None,
        "genuine_p90": float(np.percentile(genuine, 90)) if genuine.size else None,
        "genuine_p95": float(np.percentile(genuine, 95)) if genuine.size else None,
        "impostor_p1": float(np.percentile(impostor, 1)) if impostor.size else None,
        "impostor_p5": float(np.percentile(impostor, 5)) if impostor.size else None,
        "impostor_p10": float(np.percentile(impostor, 10)) if impostor.size else None,
        "num_genuine": int(genuine.size),
        "num_impostor": int(impostor.size),
    }
    return out


def _read_inventory(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _bool(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def _key(row: dict[str, Any]) -> tuple[str, str, str, bool]:
    return (row["source_id"], row["method"], str(row.get("w_max", "")), _bool(row.get("selected_dims_used")))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def select_frozen_config(config: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    inventory = _read_inventory(root / "results" / "distance_score_inventory.csv")
    cal_rows = { _key(row): row for row in inventory if row["split"] == "calibration" }
    val_rows = { _key(row): row for row in inventory if row["split"] == "validation" }
    baseline_key = ("R0_DataHub_Replay", "hard_hamming_selected", "", True)
    baseline_val_errors: np.ndarray | None = None
    if baseline_key in cal_rows and baseline_key in val_rows:
        base_cal_dist, base_cal_labels, _ = load_score_file(cal_rows[baseline_key]["score_csv"])
        base_threshold = roc_metrics_from_distances(base_cal_dist, base_cal_labels)["threshold"]
        base_val_dist, base_val_labels, _ = load_score_file(val_rows[baseline_key]["score_csv"])
        if base_threshold is not None:
            base_pred = base_val_dist <= float(base_threshold)
            baseline_val_errors = ((base_pred & (base_val_labels == 0)) | ((~base_pred) & (base_val_labels == 1)))
    cal_grid: list[dict[str, Any]] = []
    val_grid: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for key, cal_row in sorted(cal_rows.items()):
        if key not in val_rows:
            continue
        eligible = _bool(cal_row.get("candidate_for_selection")) and cal_row["method"] == "confidence_weighted_hamming"
        cal_dist, cal_labels, _cal_pair_ids = load_score_file(cal_row["score_csv"])
        val_dist, val_labels, _val_pair_ids = load_score_file(val_rows[key]["score_csv"])
        cal_metrics = roc_metrics_from_distances(cal_dist, cal_labels)
        val_metrics = roc_metrics_from_distances(val_dist, val_labels)
        threshold = cal_metrics["threshold"]
        threshold_eval = eval_at_threshold(val_dist, val_labels, float(threshold)) if threshold is not None else {}
        new_fa = 0
        if baseline_val_errors is not None and threshold is not None and len(baseline_val_errors) == len(val_labels):
            candidate_pred = val_dist <= float(threshold)
            candidate_fa = candidate_pred & (val_labels == 0)
            baseline_fa = baseline_val_errors & (val_labels == 0)
            new_fa = int(np.sum(candidate_fa & (~baseline_fa)))
        common = {
            "source_id": cal_row["source_id"],
            "checkpoint": next((s.get("checkpoint", "") for s in config["sources"] if s["source_id"] == cal_row["source_id"]), ""),
            "method": cal_row["method"],
            "w_max": cal_row.get("w_max", ""),
            "selected_dims_used": _bool(cal_row.get("selected_dims_used")),
            "selected_resource_mode": cal_row.get("selected_resource_mode", ""),
            "effective_dim": cal_row.get("effective_dim", ""),
            "eligible_for_selection": eligible,
            "normalization": "sum_weighted_mismatch_over_sum_weight",
        }
        cal_grid.append({**common, **{f"calibration_{k}": v for k, v in cal_metrics.items()}, "score_csv": cal_row["score_csv"]})
        val_record = {
            **common,
            **{f"validation_{k}": v for k, v in val_metrics.items()},
            **threshold_eval,
            "threshold_from_calibration": threshold,
            "new_FA_count": new_fa,
            "calibration_validation_eer_delta": (
                abs(float(val_metrics["EER"]) - float(cal_metrics["EER"]))
                if val_metrics["EER"] is not None and cal_metrics["EER"] is not None
                else ""
            ),
            "score_csv": val_rows[key]["score_csv"],
        }
        val_grid.append(val_record)
        if eligible and val_metrics["EER"] is not None and threshold is not None:
            candidate = {
                **common,
                "threshold": float(threshold),
                "threshold_source": "calibration_eer",
                "calibration_eer": float(cal_metrics["EER"]),
                "calibration_auc": cal_metrics["AUC"],
                "validation_eer": float(val_metrics["EER"]),
                "validation_auc": val_metrics["AUC"],
                "validation_far_at_calibration_threshold": threshold_eval.get("FAR_at_threshold"),
                "validation_frr_at_calibration_threshold": threshold_eval.get("FRR_at_threshold"),
                "new_FA_count": new_fa,
                "calibration_validation_eer_delta": val_record["calibration_validation_eer_delta"],
                "calibration_score_csv": cal_row["score_csv"],
                "validation_score_csv": val_rows[key]["score_csv"],
            }
            candidates.append(candidate)
    cal_fields = [
        "source_id",
        "checkpoint",
        "method",
        "w_max",
        "selected_dims_used",
        "selected_resource_mode",
        "effective_dim",
        "eligible_for_selection",
        "normalization",
        "calibration_EER",
        "calibration_AUC",
        "calibration_threshold",
        "calibration_FAR_at_EER",
        "calibration_FRR_at_EER",
        "score_csv",
    ]
    val_fields = [
        "source_id",
        "checkpoint",
        "method",
        "w_max",
        "selected_dims_used",
        "selected_resource_mode",
        "effective_dim",
        "eligible_for_selection",
        "normalization",
        "validation_EER",
        "validation_AUC",
        "validation_threshold",
        "validation_FAR_at_EER",
        "validation_FRR_at_EER",
        "threshold_from_calibration",
        "FAR_at_threshold",
        "FRR_at_threshold",
        "FA_count",
        "FR_count",
        "new_FA_count",
        "calibration_validation_eer_delta",
        "score_csv",
    ]
    _write_csv(root / "results" / "calibration_grid.csv", cal_grid, cal_fields)
    _write_csv(root / "results" / "validation_grid.csv", val_grid, val_fields)
    if not candidates:
        raise RuntimeError("no eligible confidence-weighted candidates found during calibration")
    def sort_key(row: dict[str, Any]) -> tuple[float, int, float, float, int]:
        source_penalty = 0 if row["source_id"] == "R0_DataHub_Replay" else 1
        return (
            float(row["validation_eer"]),
            int(row.get("new_FA_count", 0)),
            float(row.get("calibration_validation_eer_delta") or 999.0),
            float(row.get("w_max") or 999.0),
            source_penalty,
        )
    selected = min(candidates, key=sort_key)
    selected = dict(selected)
    selected.update(
        {
            "selected_before_final_test": True,
            "selection_rule": "min_validation_eer_tie_new_FA_stability_wmax_source",
            "final_test_used_for_config_selection": False,
            "deploy_candidate": False,
        }
    )
    path = root / "results" / "selected_frozen_config.json"
    path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    return selected
