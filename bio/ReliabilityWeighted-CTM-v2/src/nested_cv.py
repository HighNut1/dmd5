from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate_config import eval_at_threshold, roc_metrics_from_distances
from .embedding_loader import LoadedSource
from .pair_builder import build_final_protocol_for_indices
from .weighted_distance import compute_scores_for_pairs, load_weight_json


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _candidate_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(config["experiment_root"])
    rows: list[dict[str, Any]] = []
    with (root / "results" / "weight_config_inventory.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["formula_type"] == "baseline":
                continue
            payload = load_weight_json(row["weight_json"])
            row = dict(row)
            row["weights"] = np.asarray(payload["weights"], dtype=np.float32)
            row["effective_dim"] = int(float(row["effective_dim"]))
            rows.append(row)
    return rows


def run_nested_cv(config: dict[str, Any], sources: dict[str, LoadedSource], canonical: LoadedSource, final_indices: list[int]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    folds = int(config.get("nested_cv_folds", 5))
    seed = int(config.get("random_seed", 20260520))
    rng = np.random.default_rng(seed + 303)
    global_ids = canonical.test.global_finger_ids.astype(str)
    groups = np.asarray(sorted({str(global_ids[i]) for i in final_indices}), dtype=object)
    rng.shuffle(groups)
    fold_groups = [set(str(x) for x in arr) for arr in np.array_split(groups, folds)]
    rows = _candidate_rows(config)
    details: list[dict[str, Any]] = []
    outer_eers: list[float] = []
    selected_cache: dict[tuple[str, str], Any] = {}
    for fold_idx, heldout in enumerate(fold_groups):
        inner_indices = [int(i) for i in final_indices if str(global_ids[i]) not in heldout]
        outer_indices = [int(i) for i in final_indices if str(global_ids[i]) in heldout]
        inner_pairs = build_final_protocol_for_indices(canonical, inner_indices, f"final_nested_inner_fold{fold_idx}")
        outer_pairs = build_final_protocol_for_indices(canonical, outer_indices, f"final_nested_outer_fold{fold_idx}")
        scored: list[dict[str, Any]] = []
        for row in rows:
            source = sources.get(row["source_id"])
            if source is None:
                continue
            dist, _sum, _meta = compute_scores_for_pairs(source, inner_pairs, row["weights"], config, True, selected_cache)
            metrics = roc_metrics_from_distances(dist, inner_pairs.label)
            if metrics["EER"] is None or metrics["threshold"] is None:
                continue
            scored.append({"row": row, "metrics": metrics})
        if not scored:
            continue
        selected = min(
            scored,
            key=lambda item: (
                float(item["metrics"]["EER"]),
                -int(item["row"]["effective_dim"]),
                0 if item["row"]["source_id"] == "R0_DataHub_Replay" else 1,
            ),
        )
        row = selected["row"]
        threshold = float(selected["metrics"]["threshold"])
        outer_dist, _outer_sum, _outer_meta = compute_scores_for_pairs(sources[row["source_id"]], outer_pairs, row["weights"], config, True, selected_cache)
        outer_metrics = roc_metrics_from_distances(outer_dist, outer_pairs.label)
        threshold_eval = eval_at_threshold(outer_dist, outer_pairs.label, threshold)
        if outer_metrics["EER"] is not None and np.isfinite(float(outer_metrics["EER"])):
            outer_eers.append(float(outer_metrics["EER"]))
        details.append(
            {
                "fold": fold_idx,
                "heldout_fingers": "|".join(sorted(heldout)),
                "inner_num_pairs": int(len(inner_pairs.label)),
                "outer_num_pairs": int(len(outer_pairs.label)),
                "selected_source_id": row["source_id"],
                "selected_weight_config_id": row["weight_config_id"],
                "selected_formula_type": row["formula_type"],
                "selected_formula": row["formula"],
                "effective_dim": row["effective_dim"],
                "inner_eer": selected["metrics"]["EER"],
                "inner_auc": selected["metrics"]["AUC"],
                "inner_threshold": threshold,
                "outer_eer": outer_metrics["EER"],
                "outer_auc": outer_metrics["AUC"],
                "outer_FAR_at_inner_threshold": threshold_eval["FAR_at_threshold"],
                "outer_FRR_at_inner_threshold": threshold_eval["FRR_at_threshold"],
                "diagnostic_only": True,
                "used_for_final_config_selection": False,
            }
        )
    summary = {
        "nested_cv_mode": "final_test_group_outer_inner_stability_diagnostic",
        "num_folds": len(details),
        "nested_cv_mean_eer": float(np.mean(outer_eers)) if outer_eers else None,
        "nested_cv_std_eer": float(np.std(outer_eers)) if outer_eers else None,
        "baseline_eer": config["anchors"]["baseline_eer"],
        "nested_cv_mean_below_baseline": bool(outer_eers and float(np.mean(outer_eers)) < float(config["anchors"]["baseline_eer"])),
        "used_for_final_config_selection": False,
        "diagnostic_only": True,
    }
    _write_csv(root / "results" / "nested_cv_fold_details.csv", details, [
        "fold", "heldout_fingers", "inner_num_pairs", "outer_num_pairs", "selected_source_id", "selected_weight_config_id",
        "selected_formula_type", "selected_formula", "effective_dim", "inner_eer", "inner_auc", "inner_threshold", "outer_eer",
        "outer_auc", "outer_FAR_at_inner_threshold", "outer_FRR_at_inner_threshold", "diagnostic_only", "used_for_final_config_selection",
    ])
    _write_csv(root / "results" / "nested_cv_summary.csv", [summary], [
        "nested_cv_mode", "num_folds", "nested_cv_mean_eer", "nested_cv_std_eer", "baseline_eer",
        "nested_cv_mean_below_baseline", "used_for_final_config_selection", "diagnostic_only",
    ])
    return summary

