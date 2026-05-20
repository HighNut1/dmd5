from __future__ import annotations

import collections
import itertools
import math
from typing import Any

import numpy as np

from .fa_fr_analysis import movement, operating_error, score_summary
from .load_pair_scores import rows_to_arrays, unique_fingers
from .reporting import BASELINE_EER, ROOT, write_csv, write_json
from .stable_region_mining import candidate_region_sets


def _split_fingers(fingers: list[str], seed: int, n_folds: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(fingers)
    rng.shuffle(shuffled)
    return [list(x.astype(str)) for x in np.array_split(shuffled, n_folds)]


def _idx_for_fingers(arr: dict[str, np.ndarray], fingers: set[str]) -> np.ndarray:
    mask = np.asarray([(a in fingers and b in fingers) for a, b in zip(arr["finger_a"], arr["finger_b"])], dtype=bool)
    return np.flatnonzero(mask)


def outer_folds(rows: list[dict[str, Any]], seed: int = 20260519, n_folds: int = 5) -> list[dict[str, Any]]:
    arr = rows_to_arrays(rows)
    fingers = unique_fingers(rows)
    outer_groups = _split_fingers(fingers, seed, n_folds)
    folds: list[dict[str, Any]] = []
    for fold_id, test_group in enumerate(outer_groups):
        test_set = set(test_group)
        rest = [f for f in fingers if f not in test_set]
        inner = _split_fingers(rest, seed + 100 + fold_id, 4)
        validation_set = set(inner[0])
        calibration_set = set(f for group in inner[1:] for f in group)
        folds.append(
            {
                "fold_id": fold_id,
                "outer_test_fingers": sorted(test_set),
                "calibration_fingers": sorted(calibration_set),
                "validation_fingers": sorted(validation_set),
                "outer_test_idx": _idx_for_fingers(arr, test_set),
                "calibration_idx": _idx_for_fingers(arr, calibration_set),
                "validation_idx": _idx_for_fingers(arr, validation_set),
            }
        )
    return folds


def region_mean(scores: np.ndarray, regions: tuple[int, ...]) -> np.ndarray:
    return scores[:, np.asarray(regions, dtype=np.int64)].mean(axis=1).astype(np.float32)


def fused_score(global_scores: np.ndarray, region_scores: np.ndarray, cfg: dict[str, Any], threshold: float) -> np.ndarray:
    r = region_mean(region_scores, tuple(cfg["regions"]))
    g = global_scores.astype(np.float32)
    proposal = (float(cfg["alpha"]) * g + (1.0 - float(cfg["alpha"])) * r).astype(np.float32)
    if cfg["fusion_type"] == "global_plus_FA_penalized_region":
        return proposal
    if cfg["fusion_type"] == "global_plus_conservative_region":
        use = (g <= float(threshold)) == (r <= float(threshold))
        return np.where(use, proposal, g).astype(np.float32)
    raise ValueError(f"unknown fusion type: {cfg['fusion_type']}")


def _metrics(labels: np.ndarray, base_pred: np.ndarray, scores: np.ndarray, threshold: float, oracle: bool = False) -> dict[str, Any]:
    summary = score_summary(labels, scores, compute_auc=True) if oracle else {"eer": math.nan, "auc": math.nan, "threshold": math.nan}
    return {
        "operating_error": operating_error(labels, scores, threshold),
        "oracle_eer": summary["eer"],
        "oracle_auc": summary["auc"],
        "oracle_threshold": summary["threshold"],
        **movement(labels, base_pred, scores, threshold),
    }


def _objective(metrics: dict[str, Any], cfg: dict[str, Any]) -> float:
    total = max(1, int(metrics["baseline_FA_count"]) + int(metrics["baseline_FR_count"]) + int(metrics["candidate_FA_count"]) + int(metrics["candidate_FR_count"]))
    fa_term = max(0, int(metrics["new_FA_count"]) - int(metrics["corrected_FA_count"])) / float(total)
    return float(metrics["operating_error"]) + float(cfg["FA_penalty_lambda"]) * fa_term + float(cfg["complexity_lambda"]) * len(tuple(cfg["regions"]))


def search_variant_fold(
    variant: str,
    region_scores: np.ndarray,
    arr: dict[str, np.ndarray],
    fold: dict[str, Any],
    search_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    cal_idx = fold["calibration_idx"]
    val_idx = fold["validation_idx"]
    test_idx = fold["outer_test_idx"]
    max_subset = max(search_cfg.get("region_subset_size", [1, 2, 3]))
    candidates = candidate_region_sets(arr["labels"][cal_idx], arr["base_pred"][cal_idx], arr["global"][cal_idx], region_scores[cal_idx], max_subset=max_subset)
    allowed_sizes = set(int(x) for x in search_cfg.get("region_subset_size", [1, 2, 3]))
    candidates = [c for c in candidates if len(c) in allowed_sizes]
    grid_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for regions, alpha, fusion_type in itertools.product(
        candidates,
        search_cfg.get("alpha", [0.4, 0.5, 0.6]),
        search_cfg.get("fusion_type", ["global_plus_FA_penalized_region", "global_plus_conservative_region"]),
    ):
        score_cfg = {
            "variant": variant,
            "regions": tuple(int(x) for x in regions),
            "alpha": float(alpha),
            "fusion_type": str(fusion_type),
            "FA_penalty_lambda": 0.0,
            "complexity_lambda": 0.0,
        }
        prelim = fused_score(arr["global"][cal_idx], region_scores[cal_idx], score_cfg, threshold=float(np.median(arr["global"][cal_idx])))
        threshold = float(score_summary(arr["labels"][cal_idx], prelim, compute_auc=False)["threshold"])
        cal_score = fused_score(arr["global"][cal_idx], region_scores[cal_idx], score_cfg, threshold)
        val_score = fused_score(arr["global"][val_idx], region_scores[val_idx], score_cfg, threshold)
        cal_metrics = _metrics(arr["labels"][cal_idx], arr["base_pred"][cal_idx], cal_score, threshold, oracle=False)
        val_metrics = _metrics(arr["labels"][val_idx], arr["base_pred"][val_idx], val_score, threshold, oracle=False)
        for fa_lam, comp_lam in itertools.product(search_cfg.get("FA_penalty_lambda", [4.0, 8.0]), search_cfg.get("complexity_lambda", [0.002, 0.005])):
            cfg = {**score_cfg, "FA_penalty_lambda": float(fa_lam), "complexity_lambda": float(comp_lam)}
            val_obj = _objective(val_metrics, cfg)
            row = {
                "variant": variant,
                "fold_id": fold["fold_id"],
                "regions": "|".join(map(str, cfg["regions"])),
                "region_subset_size": len(cfg["regions"]),
                "alpha": cfg["alpha"],
                "fusion_type": cfg["fusion_type"],
                "FA_penalty_lambda": cfg["FA_penalty_lambda"],
                "complexity_lambda": cfg["complexity_lambda"],
                "frozen_threshold": threshold,
                "calibration_operating_error": cal_metrics["operating_error"],
                "validation_objective": val_obj,
                "validation_operating_error": val_metrics["operating_error"],
                "validation_corrected_FA_count": val_metrics["corrected_FA_count"],
                "validation_new_FA_count": val_metrics["new_FA_count"],
                "validation_net_error_change": val_metrics["net_error_change"],
            }
            grid_rows.append(row)
            key = (val_obj, val_metrics["operating_error"], max(0, val_metrics["new_FA_count"] - val_metrics["corrected_FA_count"]), len(cfg["regions"]))
            if best is None or key < best["_key"]:
                best = {**row, "_key": key, "config": cfg}
    assert best is not None
    cfg = best["config"]
    threshold = float(best["frozen_threshold"])
    test_score = fused_score(arr["global"][test_idx], region_scores[test_idx], cfg, threshold)
    test_metrics = _metrics(arr["labels"][test_idx], arr["base_pred"][test_idx], test_score, threshold, oracle=True)
    test_row = {
        "variant": variant,
        "fold_id": fold["fold_id"],
        "regions": "|".join(map(str, cfg["regions"])),
        "region_subset_size": len(cfg["regions"]),
        "alpha": cfg["alpha"],
        "fusion_type": cfg["fusion_type"],
        "FA_penalty_lambda": cfg["FA_penalty_lambda"],
        "complexity_lambda": cfg["complexity_lambda"],
        "frozen_threshold": threshold,
        "outer_test_eer": test_metrics["oracle_eer"],
        "outer_test_operating_error": test_metrics["operating_error"],
        "outer_test_auc": test_metrics["oracle_auc"],
        "corrected_FA_count": test_metrics["corrected_FA_count"],
        "corrected_FR_count": test_metrics["corrected_FR_count"],
        "new_FA_count": test_metrics["new_FA_count"],
        "new_FR_count": test_metrics["new_FR_count"],
        "net_error_change": test_metrics["net_error_change"],
        "beats_baseline": bool(float(test_metrics["oracle_eer"]) < BASELINE_EER),
    }
    selected = {k: v for k, v in best.items() if k not in {"_key", "config"}}
    selected["config"] = cfg
    return grid_rows, selected, test_row


def run_nested_cv_by_alignment(rows: list[dict[str, Any]], variants: dict[str, dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    arr = rows_to_arrays(rows)
    folds = outer_folds(rows, seed=int(config.get("split_seed", 20260519)), n_folds=5)
    search_cfg = config.get("search", {})
    all_grid: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    per_variant: dict[str, Any] = {}
    for variant, payload in variants.items():
        scores = payload["scores"].astype(np.float32)
        for fold in folds:
            grid, selected, test_row = search_variant_fold(variant, scores, arr, fold, search_cfg)
            all_grid.extend(grid)
            selected_rows.append({k: v for k, v in selected.items() if k != "config"})
            fold_rows.append(test_row)
    for variant in sorted({r["variant"] for r in fold_rows}):
        rows_v = [r for r in fold_rows if r["variant"] == variant]
        eers = np.asarray([float(r["outer_test_eer"]) for r in rows_v], dtype=np.float64)
        corrected = np.asarray([float(r["corrected_FA_count"]) for r in rows_v], dtype=np.float64)
        new = np.asarray([float(r["new_FA_count"]) for r in rows_v], dtype=np.float64)
        net = np.asarray([float(r["net_error_change"]) for r in rows_v], dtype=np.float64)
        per_variant[variant] = {
            "variant": variant,
            "cv_mean_eer": float(np.mean(eers)),
            "cv_std_eer": float(np.std(eers)),
            "num_folds_beating_baseline": int(np.sum(eers < BASELINE_EER)),
            "best_fold_eer": float(np.min(eers)),
            "worst_fold_eer": float(np.max(eers)),
            "mean_corrected_FA": float(np.mean(corrected)),
            "mean_new_FA": float(np.mean(new)),
            "mean_net_error_change": float(np.mean(net)),
            "selected_regions_frequency": dict(collections.Counter(str(r["regions"]) for r in rows_v)),
            "selected_alpha_frequency": dict(collections.Counter(str(r["alpha"]) for r in rows_v)),
            "selected_fusion_type_frequency": dict(collections.Counter(str(r["fusion_type"]) for r in rows_v)),
        }
    best_variant = min(per_variant, key=lambda v: (float(per_variant[v]["cv_mean_eer"]), float(per_variant[v]["cv_std_eer"]), float(per_variant[v]["mean_new_FA"])))
    summary = {
        "baseline_eer": BASELINE_EER,
        "best_variant": best_variant,
        "best": per_variant[best_variant],
        "per_variant": per_variant,
    }
    write_csv(ROOT / "results" / "nested_cv_by_alignment.csv", fold_rows)
    write_csv(ROOT / "results" / "nested_cv_selected_configs_by_alignment.csv", selected_rows)
    write_json(ROOT / "results" / "nested_cv_alignment_summary.json", summary)
    write_csv(ROOT / "results" / "nested_cv_alignment_grid.csv", all_grid)
    return {"fold_results": fold_rows, "selected": selected_rows, "summary": summary, "grid": all_grid}


def consensus_config_for_variant(fold_rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    rows = [r for r in fold_rows if r["variant"] == variant]
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["regions"]), str(row["fusion_type"]), str(row["alpha"]))
        by_key.setdefault(key, []).append(row)
    best_key = min(by_key, key=lambda k: (-len(by_key[k]), float(np.mean([float(r["outer_test_eer"]) for r in by_key[k]]))))
    sample = by_key[best_key][0]
    return {
        "variant": variant,
        "regions": tuple(int(x) for x in str(sample["regions"]).split("|") if x != ""),
        "alpha": float(sample["alpha"]),
        "fusion_type": str(sample["fusion_type"]),
        "FA_penalty_lambda": float(sample["FA_penalty_lambda"]),
        "complexity_lambda": float(sample["complexity_lambda"]),
        "threshold": float(np.mean([float(r["frozen_threshold"]) for r in rows])),
    }

