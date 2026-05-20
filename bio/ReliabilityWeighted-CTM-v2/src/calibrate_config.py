from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from .embedding_loader import LoadedSource
from .pair_builder import PairTable
from .weighted_distance import compute_scores_matrix, load_weight_json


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
    pred_genuine = np.asarray(distances, dtype=np.float32) <= float(threshold)
    labels = np.asarray(labels, dtype=np.int8)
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
    return {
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _load_weight_rows(root: Path, source_id: str, include_baseline: bool = True) -> list[dict[str, Any]]:
    rows = [r for r in _read_csv(root / "results" / "weight_config_inventory.csv") if r["source_id"] == source_id]
    out: list[dict[str, Any]] = []
    for row in rows:
        if not include_baseline and row["formula_type"] == "baseline":
            continue
        payload = load_weight_json(row["weight_json"])
        new_row: dict[str, Any] = dict(row)
        new_row["weights"] = np.asarray(payload["weights"], dtype=np.float32)
        new_row["selected_dims_used"] = str(row.get("selected_dims_used", "true")).lower() in {"true", "1", "yes"}
        new_row["effective_dim"] = int(float(row["effective_dim"]))
        new_row["nonzero_weight_count"] = int(float(row["nonzero_weight_count"]))
        new_row["weight_mean"] = float(row["weight_mean"])
        new_row["weight_std"] = float(row["weight_std"])
        out.append(new_row)
    return out


def _simplicity_priority(row: dict[str, Any]) -> int:
    order = {"discrete_012_weight": 0, "hard_gate_ternary_weight": 1, "near_zero_gate": 2, "static_continuous_weight": 3, "baseline": 4}
    return order.get(str(row.get("formula_type")), 5)


def _metrics_for_matrix(matrix: np.ndarray, labels: np.ndarray) -> list[dict[str, Any]]:
    return [roc_metrics_from_distances(matrix[:, i], labels) for i in range(matrix.shape[1])]


def select_frozen_config(config: dict[str, Any], sources: dict[str, LoadedSource], pair_tables: dict[str, PairTable]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    hard_key = f"validation_hard_top{int(config.get('selection_hard_top_percent', 20))}"
    cal_hard_key = f"calibration_hard_top{int(config.get('selection_hard_top_percent', 20))}"
    cal_grid: list[dict[str, Any]] = []
    val_grid: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    distance_inventory: list[dict[str, Any]] = []
    selected_cache: dict[tuple[str, str], Any] = {}

    baseline_val_errors: np.ndarray | None = None
    baseline_val_labels: np.ndarray | None = None

    for source_id, source in sources.items():
        weight_rows = _load_weight_rows(root, source_id, include_baseline=True)
        if not weight_rows:
            continue
        cal_random, cal_sum = compute_scores_matrix(source, pair_tables["calibration_random"], weight_rows, config, selected_cache)
        cal_hard, _ = compute_scores_matrix(source, pair_tables[cal_hard_key], weight_rows, config, selected_cache)
        val_random, val_sum = compute_scores_matrix(source, pair_tables["validation_random"], weight_rows, config, selected_cache)
        val_hard, _ = compute_scores_matrix(source, pair_tables[hard_key], weight_rows, config, selected_cache)
        cal_random_metrics = _metrics_for_matrix(cal_random, pair_tables["calibration_random"].label)
        cal_hard_metrics = _metrics_for_matrix(cal_hard, pair_tables[cal_hard_key].label)
        val_random_metrics = _metrics_for_matrix(val_random, pair_tables["validation_random"].label)
        val_hard_metrics = _metrics_for_matrix(val_hard, pair_tables[hard_key].label)
        for idx, row in enumerate(weight_rows):
            for split_name, table, sum_weights in [
                ("calibration_random", pair_tables["calibration_random"], cal_sum),
                (cal_hard_key, pair_tables[cal_hard_key], cal_sum),
                ("validation_random", pair_tables["validation_random"], val_sum),
                (hard_key, pair_tables[hard_key], val_sum),
            ]:
                distance_inventory.append(
                    {
                        "split": split_name,
                        "source_id": source_id,
                        "weight_config_id": row["weight_config_id"],
                        "formula_type": row["formula_type"],
                        "formula": row["formula"],
                        "effective_dim": row["effective_dim"],
                        "num_pairs": int(len(table.label)),
                        "num_genuine": int(np.sum(table.label == 1)),
                        "num_impostor": int(np.sum(table.label == 0)),
                        "score_csv": "",
                        "materialized_score_csv": False,
                        "sum_weight_mean": float(sum_weights[idx]) if idx < len(sum_weights) else "",
                        "candidate_for_selection": row["formula_type"] != "baseline",
                    }
                )
            cal_m = cal_random_metrics[idx]
            cal_h = cal_hard_metrics[idx]
            val_m = val_random_metrics[idx]
            val_h = val_hard_metrics[idx]
            threshold = cal_m["threshold"]
            threshold_eval = eval_at_threshold(val_random[:, idx], pair_tables["validation_random"].label, float(threshold)) if threshold is not None else {}
            if source_id == "R0_DataHub_Replay" and row["formula_type"] == "baseline" and threshold is not None:
                pred = val_random[:, idx] <= float(threshold)
                baseline_val_labels = pair_tables["validation_random"].label.copy()
                baseline_val_errors = (pred & (baseline_val_labels == 0)) | ((~pred) & (baseline_val_labels == 1))
            new_fa = 0
            if baseline_val_errors is not None and baseline_val_labels is not None and len(baseline_val_labels) == len(pair_tables["validation_random"].label) and threshold is not None:
                pred = val_random[:, idx] <= float(threshold)
                new_fa = int(np.sum((pred & (pair_tables["validation_random"].label == 0)) & (~baseline_val_errors)))
            gap = abs(float(val_m["EER"]) - float(cal_m["EER"])) if val_m["EER"] is not None and cal_m["EER"] is not None else 999.0
            penalty_dim = 0.01 if int(row["effective_dim"]) < 512 else 0.0
            penalty_gap = 0.02 if gap > float(config.get("max_cal_val_gap_without_penalty", 0.02)) else 0.0
            penalty_fa = min(0.05, new_fa / max(1, int(np.sum(pair_tables["validation_random"].label == 0))) * 2.0)
            source_penalty = 0.0 if source_id == "R0_DataHub_Replay" else float(config.get("ofg_source_tie_penalty", 0.002))
            objective = (
                float(val_m["EER"] if val_m["EER"] is not None else 1.0)
                + 0.5 * float(val_h["EER"] if val_h["EER"] is not None else 1.0)
                + penalty_dim
                + penalty_gap
                + penalty_fa
                + source_penalty
            )
            common = {
                "source_id": source_id,
                "checkpoint": source.checkpoint,
                "weight_config_id": row["weight_config_id"],
                "formula_type": row["formula_type"],
                "formula": row["formula"],
                "coefficients": row.get("coefficients", ""),
                "w_max": row.get("w_max", ""),
                "low_q": row.get("low_q", ""),
                "high_q": row.get("high_q", ""),
                "keep_ratio": row.get("keep_ratio", ""),
                "selected_dims_used": True,
                "effective_dim": row["effective_dim"],
                "nonzero_weight_count": row["nonzero_weight_count"],
                "weight_mean": row["weight_mean"],
                "weight_std": row["weight_std"],
                "eligible_for_selection": row["formula_type"] != "baseline",
            }
            cal_grid.append(
                {
                    **common,
                    "calibration_eer_random": cal_m["EER"],
                    "calibration_auc_random": cal_m["AUC"],
                    "calibration_threshold_random": cal_m["threshold"],
                    "calibration_eer_hard": cal_h["EER"],
                    "calibration_auc_hard": cal_h["AUC"],
                    "calibration_threshold_hard": cal_h["threshold"],
                }
            )
            val_grid.append(
                {
                    **common,
                    "threshold_from_calibration_random": threshold,
                    "validation_eer_random": val_m["EER"],
                    "validation_auc_random": val_m["AUC"],
                    "validation_eer_hard": val_h["EER"],
                    "validation_auc_hard": val_h["AUC"],
                    **threshold_eval,
                    "new_FA_count": new_fa,
                    "calibration_validation_eer_delta": gap,
                    "objective": objective,
                }
            )
            if row["formula_type"] != "baseline" and threshold is not None and val_m["EER"] is not None and val_h["EER"] is not None:
                candidates.append(
                    {
                        **common,
                        "threshold": float(threshold),
                        "threshold_source": "calibration_random_eer",
                        "calibration_eer_random": cal_m["EER"],
                        "calibration_eer_hard": cal_h["EER"],
                        "validation_eer_random": val_m["EER"],
                        "validation_eer_hard": val_h["EER"],
                        "objective": objective,
                        "new_FA_count": new_fa,
                        "calibration_validation_eer_delta": gap,
                        "weight_json": row["weight_json"],
                        "weight_csv": row["weight_csv"],
                    }
                )
    cal_fields = [
        "source_id", "checkpoint", "weight_config_id", "formula_type", "formula", "coefficients", "w_max", "low_q", "high_q",
        "keep_ratio", "selected_dims_used", "effective_dim", "nonzero_weight_count", "weight_mean", "weight_std",
        "eligible_for_selection", "calibration_eer_random", "calibration_auc_random", "calibration_threshold_random",
        "calibration_eer_hard", "calibration_auc_hard", "calibration_threshold_hard",
    ]
    val_fields = [
        "source_id", "checkpoint", "weight_config_id", "formula_type", "formula", "coefficients", "w_max", "low_q", "high_q",
        "keep_ratio", "selected_dims_used", "effective_dim", "nonzero_weight_count", "weight_mean", "weight_std",
        "eligible_for_selection", "threshold_from_calibration_random", "validation_eer_random", "validation_auc_random",
        "validation_eer_hard", "validation_auc_hard", "FAR_at_threshold", "FRR_at_threshold", "FA_count", "FR_count",
        "new_FA_count", "calibration_validation_eer_delta", "objective",
    ]
    inv_fields = [
        "split", "source_id", "weight_config_id", "formula_type", "formula", "effective_dim", "num_pairs", "num_genuine",
        "num_impostor", "score_csv", "materialized_score_csv", "sum_weight_mean", "candidate_for_selection",
    ]
    _write_csv(root / "results" / "calibration_grid.csv", cal_grid, cal_fields)
    _write_csv(root / "results" / "validation_grid.csv", val_grid, val_fields)
    _write_csv(root / "results" / "distance_score_inventory.csv", distance_inventory, inv_fields)
    if not candidates:
        raise RuntimeError("no eligible reliability-weighted candidates found")

    def sort_key(row: dict[str, Any]) -> tuple[float, int, int, int]:
        return (
            float(row["objective"]),
            -int(row["effective_dim"]),
            _simplicity_priority(row),
            0 if row["source_id"] == "R0_DataHub_Replay" else 1,
        )

    selected = dict(min(candidates, key=sort_key))
    selected.update(
        {
            "selected_before_final_test": True,
            "final_test_used_for_config_selection": False,
            "selection_rule": "min_validation_random_plus_half_hard_with_dim_gap_fa_penalties",
            "hard_calibration_top_percent": int(config.get("selection_hard_top_percent", 20)),
            "deploy_candidate": False,
        }
    )
    (root / "results" / "selected_frozen_config.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    return selected

