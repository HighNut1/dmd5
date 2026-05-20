from __future__ import annotations

import collections
import itertools
import math
from typing import Any

import numpy as np

from .fa_fr_analysis import movement, roc_eer_auc, score_summary
from .load_pair_scores import rows_to_arrays
from .nested_cv_protocol import outer_folds
from .reporting import BASELINE_EER, ROOT, write_csv, write_json


def _region_stats(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    arr = rows_to_arrays(rows)
    labels = arr["labels"]
    blocks = arr["blocks"]
    genuine = labels == 1
    impostor = labels == 0
    stability = 1.0 - blocks[genuine].mean(axis=0)
    separation = blocks[impostor].mean(axis=0) - blocks[genuine].mean(axis=0)
    # Full correction score for ranking only within calibration.
    scores = []
    for block in range(16):
        s = score_summary(labels, 0.5 * arr["global"] + 0.5 * blocks[:, block])
        move = movement(labels, arr["base_pred"], 0.5 * arr["global"] + 0.5 * blocks[:, block], float(s["threshold"]))
        scores.append((BASELINE_EER - s["eer"]) + 0.001 * (move["corrected_FA_count"] - move["new_FA_count"]))
    raw = np.asarray(scores, dtype=np.float32) + 0.25 * stability + 0.25 * separation
    corr = np.corrcoef(blocks.T)
    return raw, corr


def candidate_regions(
    cal_rows: list[dict[str, Any]],
    stable_subsets: list[dict[str, Any]],
    max_size: int = 4,
    exhaustive_top_combinations: bool = False,
) -> list[tuple[int, ...]]:
    scores, corr = _region_stats(cal_rows)
    order = list(np.argsort(-scores, kind="stable"))
    candidates: set[tuple[int, ...]] = set()
    for block in range(16):
        candidates.add((block,))
    candidates.add((7,))
    for row in stable_subsets[:12]:
        combo = tuple(sorted(int(x) for x in str(row["regions"]).split("|") if x != ""))
        if combo and len(combo) <= max_size:
            candidates.add(combo)
    if exhaustive_top_combinations:
        for size in range(2, max_size + 1):
            for combo in itertools.combinations(order[:8], size):
                candidates.add(tuple(sorted(combo)))
    # Correlation-diverse subsets: greedily add blocks with low mean abs correlation.
    for size in range(2, max_size + 1):
        chosen = [order[0]]
        for block in order[1:]:
            if len(chosen) >= size:
                break
            if float(np.mean(np.abs(corr[block, chosen]))) < 0.55:
                chosen.append(int(block))
        if len(chosen) == size:
            candidates.add(tuple(sorted(chosen)))
    return sorted(candidates, key=lambda c: (len(c), c))


def region_score(arr: dict[str, np.ndarray], regions: tuple[int, ...]) -> np.ndarray:
    return arr["blocks"][:, np.asarray(regions, dtype=np.int64)].mean(axis=1).astype(np.float32)


def fused_score(arr: dict[str, np.ndarray], cfg: dict[str, Any], threshold: float) -> np.ndarray:
    g = arr["global"].astype(np.float32)
    r = region_score(arr, tuple(cfg["regions"]))
    alpha = float(cfg["alpha"])
    proposal = (alpha * g + (1.0 - alpha) * r).astype(np.float32)
    ftype = str(cfg["fusion_type"])
    if ftype == "global_plus_FA_penalized_region":
        return proposal
    margin = float(cfg.get("margin_width", 0.04))
    if ftype == "global_plus_conservative_region":
        global_decision = g <= float(threshold)
        region_decision = r <= float(threshold)
        use = global_decision == region_decision
        return np.where(use, proposal, g).astype(np.float32)
    if ftype == "global_plus_margin_gate_region":
        use = np.abs(g - float(threshold)) <= margin
        return np.where(use, proposal, g).astype(np.float32)
    if ftype == "global_plus_region_if_confident":
        global_amb = np.abs(g - float(threshold)) <= margin
        region_conf = np.abs(r - float(threshold)) >= float(cfg.get("region_confidence_margin", 0.03))
        use = global_amb & region_conf
        return np.where(use, proposal, g).astype(np.float32)
    raise ValueError(f"unknown fusion_type={ftype}")


def objective(metrics: dict[str, Any], cfg: dict[str, Any]) -> float:
    total = max(1, int(metrics["num_genuine"]) + int(metrics["num_impostor"]))
    fa_term = max(0, int(metrics["new_FA_count"]) - int(metrics["corrected_FA_count"])) / float(total)
    fr_term = max(0, int(metrics["new_FR_count"]) - int(metrics["corrected_FR_count"])) / float(total)
    return (
        float(metrics["operating_error"])
        + float(cfg["FA_penalty_lambda"]) * fa_term
        + float(cfg["FR_penalty_lambda"]) * fr_term
        + float(cfg["complexity_lambda"]) * len(tuple(cfg["regions"]))
    )


def operating_metrics(labels: np.ndarray, base_pred: np.ndarray, scores: np.ndarray, threshold: float, compute_oracle: bool = True) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float32)
    pred = scores <= float(threshold)
    genuine = labels == 1
    impostor = labels == 0
    fa = impostor & pred
    fr = genuine & ~pred
    far = float(np.mean(fa[impostor])) if impostor.any() else math.nan
    frr = float(np.mean(fr[genuine])) if genuine.any() else math.nan
    oracle = score_summary(labels, scores) if compute_oracle else {"eer": math.nan, "auc": math.nan, "threshold": math.nan}
    move = movement(labels, base_pred, scores, threshold)
    return {
        "operating_error": float(0.5 * (far + frr)),
        "far": far,
        "frr": frr,
        "num_genuine": int(np.sum(genuine)),
        "num_impostor": int(np.sum(impostor)),
        "oracle_eer": oracle["eer"],
        "oracle_auc": oracle["auc"],
        "oracle_threshold": oracle["threshold"],
        **move,
    }


def search_fold(
    fold: dict[str, Any],
    stable_subsets: list[dict[str, Any]],
    search_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    cal_rows = fold["calibration_rows"]
    val_rows = fold["validation_rows"]
    test_rows = fold["outer_test_rows"]
    cal = rows_to_arrays(cal_rows)
    val = rows_to_arrays(val_rows)
    test = rows_to_arrays(test_rows)
    candidates = candidate_regions(
        cal_rows,
        stable_subsets,
        max_size=max(search_cfg.get("region_subset_size", [1, 2, 3, 4])),
        exhaustive_top_combinations=bool(search_cfg.get("exhaustive_top_combinations", False)),
    )
    candidates = [c for c in candidates if len(c) in set(search_cfg.get("region_subset_size", [1, 2, 3, 4]))]
    grid_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for regions, alpha, fusion_type in itertools.product(
        candidates,
        search_cfg.get("alpha", [0.3, 0.4, 0.5, 0.6, 0.7]),
        search_cfg.get("fusion_type", ["global_plus_FA_penalized_region", "global_plus_conservative_region", "global_plus_margin_gate_region", "global_plus_region_if_confident"]),
    ):
        margin_values = search_cfg.get("margin_width", [0.04]) if fusion_type in {"global_plus_margin_gate_region", "global_plus_region_if_confident", "global_plus_conservative_region"} else [0.0]
        conf_values = search_cfg.get("region_confidence_margin", [0.03]) if fusion_type == "global_plus_region_if_confident" else [0.0]
        for margin_width, conf_margin in itertools.product(margin_values, conf_values):
            score_cfg = {
                "regions": tuple(int(x) for x in regions),
                "alpha": float(alpha),
                "fusion_type": str(fusion_type),
                "FA_penalty_lambda": 0.0,
                "FR_penalty_lambda": 0.0,
                "complexity_lambda": 0.0,
                "margin_width": float(margin_width),
                "region_confidence_margin": float(conf_margin),
            }
            # Calibration threshold is always derived from calibration scores.
            prelim = fused_score(cal, score_cfg, threshold=float(np.median(cal["global"])))
            cal_summary = score_summary(cal["labels"], prelim, compute_auc=False)
            threshold = float(cal_summary["threshold"])
            cal_score = fused_score(cal, score_cfg, threshold)
            val_score = fused_score(val, score_cfg, threshold)
            cal_metrics = operating_metrics(cal["labels"], cal["base_pred"], cal_score, threshold, compute_oracle=False)
            val_metrics = operating_metrics(val["labels"], val["base_pred"], val_score, threshold, compute_oracle=False)
            for fa_lam, fr_lam, comp_lam in itertools.product(
                search_cfg.get("FA_penalty_lambda", [2.0, 4.0, 8.0]),
                search_cfg.get("FR_penalty_lambda", [0.0, 0.5, 1.0]),
                search_cfg.get("complexity_lambda", [0.0, 0.002, 0.005]),
            ):
                cfg = {
                    **score_cfg,
                    "FA_penalty_lambda": float(fa_lam),
                    "FR_penalty_lambda": float(fr_lam),
                    "complexity_lambda": float(comp_lam),
                }
                val_obj = objective(val_metrics, cfg)
                row = {
                    "fold_id": fold["fold_id"],
                    "regions": "|".join(map(str, cfg["regions"])),
                    "region_subset_size": len(cfg["regions"]),
                    "alpha": cfg["alpha"],
                    "fusion_type": cfg["fusion_type"],
                    "FA_penalty_lambda": cfg["FA_penalty_lambda"],
                    "FR_penalty_lambda": cfg["FR_penalty_lambda"],
                    "complexity_lambda": cfg["complexity_lambda"],
                    "margin_width": cfg["margin_width"],
                    "region_confidence_margin": cfg["region_confidence_margin"],
                    "frozen_threshold": threshold,
                    "calibration_operating_error": cal_metrics["operating_error"],
                    "calibration_oracle_eer": cal_summary["eer"],
                    "validation_objective": val_obj,
                    "validation_operating_error": val_metrics["operating_error"],
                    "validation_oracle_eer": val_metrics["oracle_eer"],
                    "validation_corrected_FA_count": val_metrics["corrected_FA_count"],
                    "validation_new_FA_count": val_metrics["new_FA_count"],
                    "validation_net_error_change": val_metrics["net_error_change"],
                }
                grid_rows.append(row)
                key = (
                    val_obj,
                    val_metrics["operating_error"],
                    max(0, val_metrics["new_FA_count"] - val_metrics["corrected_FA_count"]),
                    len(cfg["regions"]),
                )
                if best is None or key < best["_key"]:
                    best = {**row, "_key": key, "config": cfg}
    assert best is not None
    cfg = best["config"]
    threshold = float(best["frozen_threshold"])
    test_score = fused_score(test, cfg, threshold)
    test_metrics = operating_metrics(test["labels"], test["base_pred"], test_score, threshold)
    test_row = {
        "fold_id": fold["fold_id"],
        "regions": "|".join(map(str, cfg["regions"])),
        "region_subset_size": len(cfg["regions"]),
        "alpha": cfg["alpha"],
        "fusion_type": cfg["fusion_type"],
        "FA_penalty_lambda": cfg["FA_penalty_lambda"],
        "FR_penalty_lambda": cfg["FR_penalty_lambda"],
        "complexity_lambda": cfg["complexity_lambda"],
        "margin_width": cfg["margin_width"],
        "region_confidence_margin": cfg["region_confidence_margin"],
        "frozen_threshold": threshold,
        "outer_test_eer": test_metrics["oracle_eer"],
        "outer_test_operating_error": test_metrics["operating_error"],
        "outer_test_auc": test_metrics["oracle_auc"],
        "outer_test_far": test_metrics["far"],
        "outer_test_frr": test_metrics["frr"],
        "corrected_FA_count": test_metrics["corrected_FA_count"],
        "corrected_FR_count": test_metrics["corrected_FR_count"],
        "new_FA_count": test_metrics["new_FA_count"],
        "new_FR_count": test_metrics["new_FR_count"],
        "net_error_change": test_metrics["net_error_change"],
        "beats_baseline": bool(test_metrics["oracle_eer"] < BASELINE_EER),
        "fa_guardrail_passed": bool(test_metrics["new_FA_count"] <= test_metrics["corrected_FA_count"] or test_metrics["net_error_change"] < 0),
    }
    selected = {k: v for k, v in best.items() if k not in {"_key", "config"}}
    selected["config"] = cfg
    return grid_rows, selected, test_row


def run_robust_fusion_search(rows: list[dict[str, Any]], stable_subsets: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    folds = outer_folds(rows, seed=int(config.get("split_seed", 20260519)), n_folds=5)
    all_grid: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    fold_results: list[dict[str, Any]] = []
    for fold in folds:
        grid, selected, test_row = search_fold(fold, stable_subsets, config.get("search", {}))
        all_grid.extend(grid)
        selected_rows.append({k: v for k, v in selected.items() if k != "config"})
        fold_results.append(test_row)
    eers = np.asarray([float(r["outer_test_eer"]) for r in fold_results], dtype=np.float64)
    corrected_fa = np.asarray([float(r["corrected_FA_count"]) for r in fold_results], dtype=np.float64)
    new_fa = np.asarray([float(r["new_FA_count"]) for r in fold_results], dtype=np.float64)
    net = np.asarray([float(r["net_error_change"]) for r in fold_results], dtype=np.float64)
    region_freq: collections.Counter[str] = collections.Counter()
    alpha_freq: collections.Counter[str] = collections.Counter()
    fusion_freq: collections.Counter[str] = collections.Counter()
    for row in fold_results:
        for block in str(row["regions"]).split("|"):
            region_freq[block] += 1
        alpha_freq[str(row["alpha"])] += 1
        fusion_freq[str(row["fusion_type"])] += 1
    summary = {
        "baseline_eer": BASELINE_EER,
        "cv_mean_eer": float(np.mean(eers)),
        "cv_std_eer": float(np.std(eers)),
        "num_folds_beating_baseline": int(np.sum(eers < BASELINE_EER)),
        "best_fold_eer": float(np.min(eers)),
        "worst_fold_eer": float(np.max(eers)),
        "mean_corrected_FA": float(np.mean(corrected_fa)),
        "mean_new_FA": float(np.mean(new_fa)),
        "mean_net_error_change": float(np.mean(net)),
        "selected_regions_frequency": dict(region_freq),
        "selected_alpha_frequency": dict(alpha_freq),
        "selected_fusion_type_frequency": dict(fusion_freq),
    }
    write_csv(ROOT / "results" / "robust_fusion_grid.csv", all_grid)
    write_csv(ROOT / "results" / "nested_cv_selected_configs.csv", selected_rows)
    write_csv(ROOT / "results" / "nested_cv_fold_results.csv", fold_results)
    write_json(ROOT / "results" / "nested_cv_summary.json", summary)
    return {"grid": all_grid, "selected": selected_rows, "fold_results": fold_results, "summary": summary}


def consensus_config(nested_state: dict[str, Any]) -> dict[str, Any]:
    rows = nested_state["fold_results"]
    # Prefer the most common selected region set/fusion; tie-break by fold EER.
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["regions"]), str(row["fusion_type"]), str(row["alpha"]))
        by_key.setdefault(key, []).append(row)
    best_key = min(
        by_key,
        key=lambda key: (-len(by_key[key]), float(np.mean([float(r["outer_test_eer"]) for r in by_key[key]]))),
    )
    sample = by_key[best_key][0]
    return {
        "regions": tuple(int(x) for x in str(sample["regions"]).split("|") if x != ""),
        "alpha": float(sample["alpha"]),
        "fusion_type": str(sample["fusion_type"]),
        "FA_penalty_lambda": float(sample["FA_penalty_lambda"]),
        "FR_penalty_lambda": float(sample["FR_penalty_lambda"]),
        "complexity_lambda": float(sample["complexity_lambda"]),
        "margin_width": float(sample["margin_width"]),
        "region_confidence_margin": float(sample["region_confidence_margin"]),
        "threshold": float(np.mean([float(r["frozen_threshold"]) for r in rows])),
    }
