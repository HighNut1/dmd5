from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from .embedding_loader import LoadedSource
from .pair_builder import PairTable
from .ternary_code import make_ternary_code, selected_indices_by_local_id
from .ternary_distance import apply_min_effective_bits, compute_hard_hamming_scores, compute_ternary_base_from_code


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
    labels = np.asarray(labels, dtype=np.int8)
    pred_genuine = np.asarray(distances, dtype=np.float32) <= float(threshold)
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


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _sample_code_stats(source: LoadedSource, code: np.ndarray, dim_mode: str, config: dict[str, Any], selected_cache: dict[tuple[str, str], Any]) -> dict[str, Any]:
    nonzero_full = np.sum(code != 0, axis=1)
    zero_full = 1.0 - nonzero_full / float(code.shape[1])
    selected_nonzero = ""
    if dim_mode == "selected_finald4":
        key = (source.source_id, "train")
        if key not in selected_cache:
            selected_cache[key] = selected_indices_by_local_id(source.train.local_finger_ids.astype(str), config, int(code.shape[1]))
        selected_by_user = selected_cache[key][0]
        vals: list[int] = []
        local = source.train.local_finger_ids.astype(str)
        for idx in range(code.shape[0]):
            sel = selected_by_user[str(local[idx])]
            vals.append(int(np.count_nonzero(code[idx, sel] != 0)))
        selected_nonzero = float(np.mean(vals)) if vals else ""
    return {
        "average_nonzero_bits": float(np.mean(nonzero_full)),
        "average_zero_ratio": float(np.mean(zero_full)),
        "selected_nonzero_bits": selected_nonzero,
    }


def _simplicity_sort(row: dict[str, Any]) -> tuple[int, int, float, int, float]:
    dim_priority = 0 if row["dim_mode"] == "selected_finald4" else 1
    source_priority = 0 if row["source_id"] == "R0_DataHub_Replay" else 1
    return (
        dim_priority,
        -int(float(row.get("effective_bits_mean") or 0)),
        float(row.get("tau") or 999.0),
        source_priority,
        float(row.get("validation_eer_hard") or 999.0),
    )


def select_frozen_config(config: dict[str, Any], sources: dict[str, LoadedSource], pair_tables: dict[str, PairTable]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    selected_available = bool(config.get("selected_dims_available", True))
    dim_modes = ["selected_finald4", "full1024"] if selected_available else ["full1024"]
    hard_top = int(config.get("selection_hard_top_percent", 20))
    cal_hard_key = f"calibration_hard_top{hard_top}"
    val_hard_key = f"validation_hard_top{hard_top}"
    minbits_grid = [int(x) for x in config.get("min_effective_bits_grid", [256, 384, 512])]
    tau_grid = [float(x) for x in config.get("tau_grid", [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2])]
    selected_cache: dict[tuple[str, str], Any] = {}
    cal_grid: list[dict[str, Any]] = []
    val_grid: list[dict[str, Any]] = []
    code_inventory: list[dict[str, Any]] = []
    distance_inventory: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    baseline_val_errors: np.ndarray | None = None
    if "R0_DataHub_Replay" in sources:
        base_cal, _ = compute_hard_hamming_scores(sources["R0_DataHub_Replay"], pair_tables["calibration_random"], "selected_finald4" if selected_available else "full1024", config, selected_cache)
        base_metrics = roc_metrics_from_distances(base_cal, pair_tables["calibration_random"].label)
        if base_metrics["threshold"] is not None:
            base_val, _ = compute_hard_hamming_scores(sources["R0_DataHub_Replay"], pair_tables["validation_random"], "selected_finald4" if selected_available else "full1024", config, selected_cache)
            pred = base_val <= float(base_metrics["threshold"])
            labels = pair_tables["validation_random"].label
            baseline_val_errors = (pred & (labels == 0)) | ((~pred) & (labels == 1))

    for source_id, source in sources.items():
        if not source.valid_for_reliability or source.train.z is None:
            continue
        for tau in tau_grid:
            train_code = make_ternary_code(source.train.z, tau)
            for dim_mode in dim_modes:
                sample_stats = _sample_code_stats(source, train_code, dim_mode, config, selected_cache)
                split_cache: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
                for split_name in ["calibration_random", cal_hard_key, "validation_random", val_hard_key]:
                    split_cache[split_name] = compute_ternary_base_from_code(source, pair_tables[split_name], train_code, dim_mode, config, selected_cache)
                    base, eff, meta = split_cache[split_name]
                    distance_inventory.append(
                        {
                            "split": split_name,
                            "source_id": source_id,
                            "tau": tau,
                            "dim_mode": dim_mode,
                            "num_pairs": int(len(pair_tables[split_name].label)),
                            "num_genuine": int(np.sum(pair_tables[split_name].label == 1)),
                            "num_impostor": int(np.sum(pair_tables[split_name].label == 0)),
                            "effective_bits_mean": meta["effective_bits_mean"],
                            "effective_bits_p5": meta["effective_bits_p5"],
                            "base_score_materialized": False,
                            "score_csv": "",
                        }
                    )
                cal_base, cal_eff, cal_meta = split_cache["calibration_random"]
                cal_h_base, cal_h_eff, cal_h_meta = split_cache[cal_hard_key]
                val_base, val_eff, val_meta = split_cache["validation_random"]
                val_h_base, val_h_eff, val_h_meta = split_cache[val_hard_key]
                code_inventory.append(
                    {
                        "source_id": source_id,
                        "checkpoint": source.checkpoint,
                        "tau": tau,
                        "dim_mode": dim_mode,
                        **sample_stats,
                        "pair_effective_bits_mean": cal_meta["effective_bits_mean"],
                        "pair_effective_bits_p5": cal_meta["effective_bits_p5"],
                        "low_effective_pair_ratio": float(np.mean(cal_eff < int(config.get("low_effective_bits_reference", 384)))),
                        "selected_dims_available": selected_available,
                    }
                )
                for minbits in minbits_grid:
                    cal_dist, cal_invalid = apply_min_effective_bits(cal_base, cal_eff, minbits)
                    cal_h_dist, cal_h_invalid = apply_min_effective_bits(cal_h_base, cal_h_eff, minbits)
                    val_dist, val_invalid = apply_min_effective_bits(val_base, val_eff, minbits)
                    val_h_dist, val_h_invalid = apply_min_effective_bits(val_h_base, val_h_eff, minbits)
                    cal_m = roc_metrics_from_distances(cal_dist, pair_tables["calibration_random"].label)
                    cal_h_m = roc_metrics_from_distances(cal_h_dist, pair_tables[cal_hard_key].label)
                    val_m = roc_metrics_from_distances(val_dist, pair_tables["validation_random"].label)
                    val_h_m = roc_metrics_from_distances(val_h_dist, pair_tables[val_hard_key].label)
                    threshold = cal_m["threshold"]
                    threshold_eval = eval_at_threshold(val_dist, pair_tables["validation_random"].label, float(threshold)) if threshold is not None else {}
                    new_fa = 0
                    if baseline_val_errors is not None and threshold is not None and len(baseline_val_errors) == len(val_dist):
                        pred = val_dist <= float(threshold)
                        labels = pair_tables["validation_random"].label
                        new_fa = int(np.sum((pred & (labels == 0)) & (~baseline_val_errors)))
                    gap = abs(float(val_m["EER"]) - float(cal_m["EER"])) if val_m["EER"] is not None and cal_m["EER"] is not None else 999.0
                    eff_mean = float(val_meta["effective_bits_mean"])
                    eff_p5 = float(val_meta["effective_bits_p5"])
                    invalid_ratio = float(np.mean(val_invalid))
                    penalty_low_eff = (0.02 if eff_mean < 512 else 0.0) + (0.02 if eff_p5 < 384 else 0.0)
                    penalty_invalid = invalid_ratio * 0.2
                    penalty_gap = 0.02 if gap > float(config.get("max_cal_val_gap_without_penalty", 0.02)) else 0.0
                    penalty_fa = min(0.05, new_fa / max(1, int(np.sum(pair_tables["validation_random"].label == 0))) * 2.0)
                    source_penalty = 0.0 if source_id == "R0_DataHub_Replay" else float(config.get("ofg_source_tie_penalty", 0.002))
                    dim_penalty = 0.0 if dim_mode == "selected_finald4" else float(config.get("full1024_diagnostic_penalty", 0.05))
                    objective = (
                        float(val_m["EER"] if val_m["EER"] is not None else 1.0)
                        + 0.5 * float(val_h_m["EER"] if val_h_m["EER"] is not None else 1.0)
                        + penalty_low_eff
                        + penalty_invalid
                        + penalty_gap
                        + penalty_fa
                        + source_penalty
                        + dim_penalty
                    )
                    common = {
                        "source_id": source_id,
                        "checkpoint": source.checkpoint,
                        "tau": tau,
                        "min_effective_bits": minbits,
                        "dim_mode": dim_mode,
                        "effective_bits_mean": eff_mean,
                        "effective_bits_p5": eff_p5,
                        "validation_invalid_pair_ratio": invalid_ratio,
                    }
                    cal_grid.append(
                        {
                            **common,
                            "calibration_eer_random": cal_m["EER"],
                            "calibration_auc_random": cal_m["AUC"],
                            "calibration_threshold_random": cal_m["threshold"],
                            "calibration_invalid_pair_ratio": float(np.mean(cal_invalid)),
                            "calibration_eer_hard": cal_h_m["EER"],
                            "calibration_auc_hard": cal_h_m["AUC"],
                            "calibration_threshold_hard": cal_h_m["threshold"],
                            "calibration_hard_invalid_pair_ratio": float(np.mean(cal_h_invalid)),
                        }
                    )
                    val_record = {
                        **common,
                        "threshold_from_calibration_random": threshold,
                        "validation_eer_random": val_m["EER"],
                        "validation_auc_random": val_m["AUC"],
                        "validation_eer_hard": val_h_m["EER"],
                        "validation_auc_hard": val_h_m["AUC"],
                        **threshold_eval,
                        "new_FA_count": new_fa,
                        "calibration_validation_eer_delta": gap,
                        "objective": objective,
                    }
                    val_grid.append(val_record)
                    eligible = bool((dim_mode == "selected_finald4" or not selected_available) and eff_mean >= 384 and threshold is not None)
                    if eligible and val_m["EER"] is not None and val_h_m["EER"] is not None:
                        candidates.append(
                            {
                                **common,
                                "threshold": float(threshold),
                                "threshold_source": "calibration_random_eer",
                                "calibration_eer_random": cal_m["EER"],
                                "calibration_eer_hard": cal_h_m["EER"],
                                "validation_eer_random": val_m["EER"],
                                "validation_eer_hard": val_h_m["EER"],
                                "objective": objective,
                                "selected_before_final_test": True,
                                "final_test_used_for_config_selection": False,
                            }
                        )
    cal_fields = [
        "source_id", "checkpoint", "tau", "min_effective_bits", "dim_mode", "effective_bits_mean", "effective_bits_p5",
        "validation_invalid_pair_ratio", "calibration_eer_random", "calibration_auc_random", "calibration_threshold_random",
        "calibration_invalid_pair_ratio", "calibration_eer_hard", "calibration_auc_hard", "calibration_threshold_hard",
        "calibration_hard_invalid_pair_ratio",
    ]
    val_fields = [
        "source_id", "checkpoint", "tau", "min_effective_bits", "dim_mode", "effective_bits_mean", "effective_bits_p5",
        "validation_invalid_pair_ratio", "threshold_from_calibration_random", "validation_eer_random", "validation_auc_random",
        "validation_eer_hard", "validation_auc_hard", "FAR_at_threshold", "FRR_at_threshold", "FA_count", "FR_count",
        "new_FA_count", "calibration_validation_eer_delta", "objective",
    ]
    code_fields = [
        "source_id", "checkpoint", "tau", "dim_mode", "average_nonzero_bits", "average_zero_ratio", "selected_nonzero_bits",
        "pair_effective_bits_mean", "pair_effective_bits_p5", "low_effective_pair_ratio", "selected_dims_available",
    ]
    dist_fields = [
        "split", "source_id", "tau", "dim_mode", "num_pairs", "num_genuine", "num_impostor", "effective_bits_mean",
        "effective_bits_p5", "base_score_materialized", "score_csv",
    ]
    _write_csv(root / "results" / "calibration_grid.csv", cal_grid, cal_fields)
    _write_csv(root / "results" / "validation_grid.csv", val_grid, val_fields)
    _write_csv(root / "results" / "ternary_code_inventory.csv", code_inventory, code_fields)
    _write_csv(root / "results" / "distance_score_inventory.csv", distance_inventory, dist_fields)
    if not candidates:
        raise RuntimeError("no eligible ternary CTM candidates found")

    def sort_key(row: dict[str, Any]) -> tuple[float, tuple[int, int, float, int, float]]:
        return (float(row["objective"]), _simplicity_sort(row))

    selected = dict(min(candidates, key=sort_key))
    selected.update(
        {
            "selection_rule": "min_validation_random_plus_half_hard_with_effective_invalid_gap_fa_penalties",
            "hard_calibration_top_percent": hard_top,
            "deploy_candidate": False,
        }
    )
    (root / "results" / "selected_frozen_config.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    return selected

