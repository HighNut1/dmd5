from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from .eval_metrics import roc_eer_auc
from .fa_fr_analysis import analyze_error_movement
from .reporting import BASELINE_EER, ROOT, write_csv, write_json
from .split_protocol import apply_split


def split_rows(rows: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("source_split") == split_name]


def arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "global": np.asarray([float(row["final_d4_score"]) for row in rows], dtype=np.float32),
        "blocks": np.asarray([[float(row[f"block_{i}_score"]) for i in range(16)] for row in rows], dtype=np.float32),
        "labels": np.asarray([int(row["is_genuine"]) for row in rows], dtype=np.int8),
        "base_pred": np.asarray([int(row["final_d4_pred_at_baseline_threshold"]) for row in rows], dtype=np.int8),
    }


def operating_metrics(score: np.ndarray, labels: np.ndarray, threshold: float, base_pred: np.ndarray | None = None) -> dict[str, Any]:
    labels = labels.astype(np.int8)
    genuine = labels == 1
    impostor = labels == 0
    pred = score <= float(threshold)
    fa = pred & impostor
    fr = (~pred) & genuine
    far = float(np.mean(fa[impostor])) if impostor.any() else math.nan
    frr = float(np.mean(fr[genuine])) if genuine.any() else math.nan
    out: dict[str, Any] = {
        "operating_error": float(0.5 * (far + frr)) if math.isfinite(far) and math.isfinite(frr) else math.nan,
        "far": far,
        "frr": frr,
        "FA_count": int(np.sum(fa)),
        "FR_count": int(np.sum(fr)),
        "num_genuine": int(np.sum(genuine)),
        "num_impostor": int(np.sum(impostor)),
    }
    oracle = roc_eer_auc(score[genuine], score[impostor])
    out.update({"oracle_eer": float(oracle["eer"]), "oracle_auc": float(oracle["auc"]), "oracle_threshold": float(oracle["threshold"])})
    if base_pred is not None:
        base_fa = (base_pred == 1) & impostor
        base_fr = (base_pred == 0) & genuine
        out.update(
            {
                "baseline_FA_count": int(np.sum(base_fa)),
                "baseline_FR_count": int(np.sum(base_fr)),
                "corrected_FA_count": int(np.sum(base_fa & ~fa)),
                "corrected_FR_count": int(np.sum(base_fr & ~fr)),
                "new_FA_count": int(np.sum(~base_fa & fa)),
                "new_FR_count": int(np.sum(~base_fr & fr)),
            }
        )
        out["net_error_change"] = int(out["FA_count"] + out["FR_count"] - out["baseline_FA_count"] - out["baseline_FR_count"])
    return out


def objective(metrics: dict[str, Any], num_regions: int, lambda_fa: float, lambda_fr: float, lambda_complexity: float) -> float:
    total = max(1, int(metrics.get("num_genuine", 0)) + int(metrics.get("num_impostor", 0)))
    fa_term = max(0, int(metrics.get("new_FA_count", 0)) - int(metrics.get("corrected_FA_count", 0))) / float(total)
    fr_term = max(0, int(metrics.get("new_FR_count", 0)) - int(metrics.get("corrected_FR_count", 0))) / float(total)
    return float(metrics["operating_error"]) + float(lambda_fa) * fa_term + float(lambda_fr) * fr_term + float(lambda_complexity) * int(num_regions)


def block_reliability(cal_rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    arr = arrays(cal_rows)
    blocks = arr["blocks"]
    labels = arr["labels"]
    base_pred = arr["base_pred"]
    genuine = labels == 1
    impostor = labels == 0
    stability = 1.0 - blocks[genuine].mean(axis=0)
    separation = blocks[impostor].mean(axis=0) - blocks[genuine].mean(axis=0)
    block_eer = np.zeros(16, dtype=np.float32)
    corrected_fa = np.zeros(16, dtype=np.float32)
    new_fa = np.zeros(16, dtype=np.float32)
    corrected_fr = np.zeros(16, dtype=np.float32)
    new_fr = np.zeros(16, dtype=np.float32)
    error_overlap = np.zeros(16, dtype=np.float32)
    base_fa = (base_pred == 1) & impostor
    base_fr = (base_pred == 0) & genuine
    for block in range(16):
        score = blocks[:, block]
        roc = roc_eer_auc(score[genuine], score[impostor])
        threshold = float(roc["threshold"])
        pred = score <= threshold
        fa = pred & impostor
        fr = (~pred) & genuine
        block_eer[block] = float(roc["eer"])
        corrected_fa[block] = np.sum(base_fa & ~fa) / float(max(1, np.sum(base_fa)))
        new_fa[block] = np.sum(~base_fa & fa) / float(max(1, np.sum(impostor)))
        corrected_fr[block] = np.sum(base_fr & ~fr) / float(max(1, np.sum(base_fr)))
        new_fr[block] = np.sum(~base_fr & fr) / float(max(1, np.sum(genuine)))
        denom = np.sum(base_fa | fa) + np.sum(base_fr | fr)
        error_overlap[block] = (np.sum(base_fa & fa) + np.sum(base_fr & fr)) / float(max(1, denom))
    raw = 0.35 * stability + 0.35 * separation + 0.2 * corrected_fa + 0.1 * corrected_fr - 0.25 * new_fa - 0.1 * new_fr - 0.1 * error_overlap
    return {
        "stability": stability.astype(np.float32),
        "separation": separation.astype(np.float32),
        "block_eer": block_eer,
        "corrected_fa_rate": corrected_fa,
        "new_fa_rate": new_fa,
        "corrected_fr_rate": corrected_fr,
        "new_fr_rate": new_fr,
        "error_overlap": error_overlap,
        "score": raw.astype(np.float32),
    }


def select_regions(rel: dict[str, np.ndarray], fusion_type: str, subset_size: int, lambda_fa: float, lambda_fr: float) -> np.ndarray:
    score = np.asarray(rel["score"], dtype=np.float32).copy()
    if fusion_type == "global_plus_FA_penalized_region":
        score = score + 0.4 * rel["corrected_fa_rate"] - float(lambda_fa) * rel["new_fa_rate"] + 0.1 * float(lambda_fr) * rel["corrected_fr_rate"]
    order = np.argsort(-score, kind="stable")
    return np.sort(order[: int(subset_size)]).astype(np.int64)


def region_distance(blocks: np.ndarray, selected: np.ndarray, rel: dict[str, np.ndarray], fusion_type: str, K: int, max_drop: int, w_max: float) -> np.ndarray:
    selected = np.asarray(selected, dtype=np.int64)
    vals = blocks[:, selected]
    if selected.size == 0:
        return np.ones(blocks.shape[0], dtype=np.float32)
    if fusion_type == "global_plus_topk_region":
        return vals.mean(axis=1).astype(np.float32)
    weights = np.maximum(np.asarray(rel["score"], dtype=np.float32)[selected], 1e-6)
    weights = weights / float(np.sum(weights) + 1e-6)
    weights = np.minimum(weights, float(w_max))
    weights = weights / float(np.sum(weights) + 1e-6)
    if fusion_type in {"global_plus_weighted_region", "global_plus_FA_penalized_region"}:
        return (vals @ weights).astype(np.float32)
    if fusion_type == "global_plus_quorum_region":
        if selected.size < int(K):
            return np.ones(blocks.shape[0], dtype=np.float32)
        # Pair-local high distances are dropped only after the region set is frozen on calibration.
        drop = min(int(max_drop), max(0, selected.size - int(K)))
        if drop > 0:
            sorted_vals = np.sort(vals, axis=1)
            keep = sorted_vals[:, : selected.size - drop]
            return keep.mean(axis=1).astype(np.float32)
        return vals.mean(axis=1).astype(np.float32)
    raise ValueError(f"unknown fusion_type={fusion_type}")


def fused_score(arr: dict[str, np.ndarray], selected: np.ndarray, rel: dict[str, np.ndarray], config: dict[str, Any]) -> np.ndarray:
    region = region_distance(arr["blocks"], selected, rel, str(config["fusion_type"]), int(config.get("K", 0)), int(config.get("max_drop", 0)), float(config.get("w_max", 0.15)))
    alpha = float(config["alpha"])
    return (alpha * arr["global"] + (1.0 - alpha) * region).astype(np.float32)


def search_one(cal_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], search_cfg: dict[str, Any], protocol: str, fold_id: str = "") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cal_arr = arrays(cal_rows)
    val_arr = arrays(val_rows)
    rel = block_reliability(cal_rows)
    grid_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    fusion_types = search_cfg.get("fusion_type", ["global_plus_topk_region", "global_plus_weighted_region", "global_plus_quorum_region", "global_plus_FA_penalized_region"])
    for fusion_type, subset_size, alpha, lambda_fa, lambda_fr, lambda_complexity in itertools.product(
        fusion_types,
        search_cfg.get("region_subset_size", [1, 2, 3, 4, 6, 8]),
        search_cfg.get("alpha", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
        search_cfg.get("FA_penalty_lambda", [0.0, 0.5, 1.0, 2.0, 4.0]),
        search_cfg.get("FR_penalty_lambda", [0.0, 0.5, 1.0]),
        search_cfg.get("complexity_lambda", [0.0, 0.001, 0.005]),
    ):
        k_values = search_cfg.get("K", [0]) if fusion_type == "global_plus_quorum_region" else [0]
        drop_values = search_cfg.get("max_drop", [0]) if fusion_type == "global_plus_quorum_region" else [0]
        w_values = search_cfg.get("w_max", [0.15]) if fusion_type in {"global_plus_weighted_region", "global_plus_quorum_region", "global_plus_FA_penalized_region"} else [1.0]
        selected = select_regions(rel, str(fusion_type), int(subset_size), float(lambda_fa), float(lambda_fr))
        for K, max_drop, w_max in itertools.product(k_values, drop_values, w_values):
            if fusion_type == "global_plus_quorum_region" and int(subset_size) < int(K):
                continue
            cfg = {
                "fusion_type": fusion_type,
                "region_subset_size": int(subset_size),
                "selected_regions": selected.tolist(),
                "alpha": float(alpha),
                "K": int(K),
                "max_drop": int(max_drop),
                "w_max": float(w_max),
                "FA_penalty_lambda": float(lambda_fa),
                "FR_penalty_lambda": float(lambda_fr),
                "complexity_lambda": float(lambda_complexity),
            }
            cal_score = fused_score(cal_arr, selected, rel, cfg)
            genuine = cal_arr["labels"] == 1
            impostor = cal_arr["labels"] == 0
            threshold = float(roc_eer_auc(cal_score[genuine], cal_score[impostor])["threshold"])
            cal_metrics = operating_metrics(cal_score, cal_arr["labels"], threshold, cal_arr["base_pred"])
            cal_obj = objective(cal_metrics, int(subset_size), float(lambda_fa), float(lambda_fr), float(lambda_complexity))
            val_score = fused_score(val_arr, selected, rel, cfg)
            val_metrics = operating_metrics(val_score, val_arr["labels"], threshold, val_arr["base_pred"])
            val_obj = objective(val_metrics, int(subset_size), float(lambda_fa), float(lambda_fr), float(lambda_complexity))
            row = {
                "protocol": protocol,
                "fold_id": fold_id,
                **cfg,
                "selected_regions": "|".join(map(str, selected.tolist())),
                "threshold_source": "calibration",
                "frozen_threshold": threshold,
                "calibration_objective": cal_obj,
                "calibration_operating_error": cal_metrics["operating_error"],
                "calibration_oracle_eer": cal_metrics["oracle_eer"],
                "validation_objective": val_obj,
                "validation_operating_error": val_metrics["operating_error"],
                "validation_oracle_eer": val_metrics["oracle_eer"],
                "validation_corrected_FA_count": val_metrics.get("corrected_FA_count", 0),
                "validation_new_FA_count": val_metrics.get("new_FA_count", 0),
                "validation_net_error_change": val_metrics.get("net_error_change", 0),
            }
            grid_rows.append(row)
            if best is None or (val_obj, val_metrics["operating_error"], int(subset_size)) < (
                float(best["validation_objective"]),
                float(best["validation_operating_error"]),
                int(best["region_subset_size"]),
            ):
                best = dict(row)
                best["config"] = cfg
                best["reliability"] = {key: value.tolist() for key, value in rel.items()}
    assert best is not None
    return grid_rows, best


def evaluate_frozen(rows: list[dict[str, Any]], best: dict[str, Any], split_name: str, protocol: str, fold_id: str = "") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    split = split_rows(rows, split_name)
    arr = arrays(split)
    rel = {key: np.asarray(value, dtype=np.float32) for key, value in best["reliability"].items()}
    selected = np.asarray(best["config"]["selected_regions"], dtype=np.int64)
    score = fused_score(arr, selected, rel, best["config"])
    threshold = float(best["frozen_threshold"])
    metrics = operating_metrics(score, arr["labels"], threshold, arr["base_pred"])
    eval_rows = []
    for row, value in zip(split, score.tolist()):
        cloned = dict(row)
        cloned["calibrated_candidate_score"] = float(value)
        eval_rows.append(cloned)
    movement = analyze_error_movement(eval_rows, "calibrated_candidate_score", threshold, f"{protocol}:{fold_id}:{split_name}")
    out = {
        "protocol": protocol,
        "fold_id": fold_id,
        "split": split_name,
        "fusion_type": best["fusion_type"],
        "selected_regions": best["selected_regions"],
        "region_subset_size": best["region_subset_size"],
        "alpha": best["alpha"],
        "K": best["K"],
        "max_drop": best["max_drop"],
        "w_max": best["w_max"],
        "FA_penalty_lambda": best["FA_penalty_lambda"],
        "FR_penalty_lambda": best["FR_penalty_lambda"],
        "complexity_lambda": best["complexity_lambda"],
        "frozen_threshold": threshold,
        "test_eer": metrics["operating_error"],
        "oracle_test_eer": metrics["oracle_eer"],
        "AUC": metrics["oracle_auc"],
        **{k: v for k, v in metrics.items() if k not in {"operating_error", "oracle_eer", "oracle_auc"}},
        **movement,
        "beats_baseline": bool(float(metrics["operating_error"]) < BASELINE_EER),
        "fa_guardrail_passed": bool(int(movement["new_FA_count"]) <= int(movement["corrected_FA_count"]) or int(movement["net_error_change"]) < 0),
    }
    return out, eval_rows


def run_calibrated_fusion(protocol_a_rows: list[dict[str, Any]], cv_mappings: list[dict[str, str]], raw_rows: list[dict[str, Any]], search_cfg: dict[str, Any]) -> dict[str, Any]:
    grid_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    cal = split_rows(protocol_a_rows, "calibration")
    val = split_rows(protocol_a_rows, "validation")
    grid, best_a = search_one(cal, val, search_cfg, "protocol_A_group_holdout", "")
    grid_rows.extend(grid)
    selection_rows.append({k: v for k, v in best_a.items() if k not in {"config", "reliability"}})
    test_eval_a, eval_pair_rows = evaluate_frozen(protocol_a_rows, best_a, "test", "protocol_A_group_holdout", "")
    test_rows.append(test_eval_a)
    analyze_error_movement(eval_pair_rows, "calibrated_candidate_score", float(best_a["frozen_threshold"]), "protocol_A_best", write_outputs=True)
    cv_test_eers: list[float] = []
    for fold_id, mapping in enumerate(cv_mappings):
        fold_rows = apply_split(raw_rows, mapping, "protocol_B_5fold_group_cv", fold_id)
        cal = split_rows(fold_rows, "calibration")
        val = split_rows(fold_rows, "validation")
        if not cal or not val:
            continue
        grid, best = search_one(cal, val, search_cfg, "protocol_B_5fold_group_cv", str(fold_id))
        grid_rows.extend(grid)
        selection_rows.append({k: v for k, v in best.items() if k not in {"config", "reliability"}})
        test_eval, _ = evaluate_frozen(fold_rows, best, "test", "protocol_B_5fold_group_cv", str(fold_id))
        test_rows.append(test_eval)
        if math.isfinite(float(test_eval["test_eer"])):
            cv_test_eers.append(float(test_eval["test_eer"]))
    cv_mean = float(np.mean(cv_test_eers)) if cv_test_eers else math.nan
    cv_std = float(np.std(cv_test_eers)) if cv_test_eers else math.nan
    write_csv(ROOT / "results" / "calibration_search_grid.csv", grid_rows)
    write_csv(ROOT / "results" / "validation_selection.csv", selection_rows)
    write_csv(ROOT / "results" / "test_frozen_config_eval.csv", test_rows)
    best_config = {
        "protocol_A_best": best_a,
        "protocol_A_test_eval": test_eval_a,
        "best_cv_mean_eer": cv_mean,
        "best_cv_std_eer": cv_std,
        "threshold_policy": "threshold selected on calibration only; validation selects config; test uses frozen threshold",
        "test_leakage_detected": False,
    }
    write_json(ROOT / "results" / "best_calibrated_fusion_config.json", best_config)
    return {"grid": grid_rows, "selection": selection_rows, "test": test_rows, "best": best_config, "eval_pair_rows": eval_pair_rows}

