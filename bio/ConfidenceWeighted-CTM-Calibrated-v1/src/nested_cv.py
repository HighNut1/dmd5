from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate_config import eval_at_threshold, roc_metrics_from_distances
from .embedding_loader import LoadedSource
from .pair_builder import build_final_protocol_for_indices
from .weighted_distance import compute_scores_for_pairs


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def run_nested_cv(config: dict[str, Any], sources: dict[str, LoadedSource], canonical: LoadedSource, specs: list[dict[str, Any]], final_indices: list[int]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    folds = int(config.get("nested_cv_folds", 5))
    seed = int(config.get("random_seed", 20260520))
    rng = np.random.default_rng(seed)
    test_global = canonical.test.global_finger_ids.astype(str)
    groups = sorted({str(test_global[i]) for i in final_indices})
    shuffled = np.asarray(groups, dtype=object)
    rng.shuffle(shuffled)
    fold_groups = [set(str(x) for x in arr) for arr in np.array_split(shuffled, folds)]
    candidate_specs = [s for s in specs if s.get("candidate_for_selection") and s["method"] == "confidence_weighted_hamming"]
    details: list[dict[str, Any]] = []
    outer_eers: list[float] = []
    selected_cache: dict[tuple[str, str], Any] = {}
    for fold_idx, heldout in enumerate(fold_groups):
        inner_indices = [i for i in final_indices if str(test_global[i]) not in heldout]
        outer_indices = [i for i in final_indices if str(test_global[i]) in heldout]
        inner_pairs = build_final_protocol_for_indices(canonical, inner_indices, f"final_nested_inner_fold{fold_idx}")
        outer_pairs = build_final_protocol_for_indices(canonical, outer_indices, f"final_nested_outer_fold{fold_idx}")
        scored: list[dict[str, Any]] = []
        for spec in candidate_specs:
            source = sources.get(spec["source_id"])
            if source is None:
                continue
            inner_dist, _inner_weight, _inner_meta = compute_scores_for_pairs(source, inner_pairs, spec, config, selected_cache)
            inner_metrics = roc_metrics_from_distances(inner_dist, inner_pairs.label)
            if inner_metrics["EER"] is None or inner_metrics["threshold"] is None:
                continue
            scored.append({"spec": spec, "inner_metrics": inner_metrics})
        if not scored:
            continue
        selected = min(
            scored,
            key=lambda row: (
                float(row["inner_metrics"]["EER"]),
                float(row["spec"].get("w_max") or 999.0),
                0 if row["spec"]["source_id"] == "R0_DataHub_Replay" else 1,
            ),
        )
        spec = selected["spec"]
        threshold = float(selected["inner_metrics"]["threshold"])
        outer_dist, _outer_weight, _outer_meta = compute_scores_for_pairs(sources[spec["source_id"]], outer_pairs, spec, config, selected_cache)
        outer_metrics = roc_metrics_from_distances(outer_dist, outer_pairs.label)
        threshold_eval = eval_at_threshold(outer_dist, outer_pairs.label, threshold)
        outer_eer = float(outer_metrics["EER"]) if outer_metrics["EER"] is not None else float("nan")
        if np.isfinite(outer_eer):
            outer_eers.append(outer_eer)
        details.append(
            {
                "fold": fold_idx,
                "heldout_fingers": "|".join(sorted(heldout)),
                "inner_num_pairs": int(len(inner_pairs.label)),
                "outer_num_pairs": int(len(outer_pairs.label)),
                "selected_source_id": spec["source_id"],
                "selected_method": spec["method"],
                "selected_w_max": spec.get("w_max", ""),
                "selected_dims_used": bool(spec.get("selected_dims_used")),
                "inner_eer": selected["inner_metrics"]["EER"],
                "inner_auc": selected["inner_metrics"]["AUC"],
                "inner_threshold": threshold,
                "outer_eer": outer_metrics["EER"],
                "outer_auc": outer_metrics["AUC"],
                "outer_FAR_at_inner_threshold": threshold_eval["FAR_at_threshold"],
                "outer_FRR_at_inner_threshold": threshold_eval["FRR_at_threshold"],
                "diagnostic_only": True,
                "used_for_final_config_selection": False,
            }
        )
    mean_eer = float(np.mean(outer_eers)) if outer_eers else None
    std_eer = float(np.std(outer_eers)) if outer_eers else None
    summary = {
        "nested_cv_mode": "final_test_group_outer_inner_stability_diagnostic",
        "num_folds": len(details),
        "nested_cv_mean_eer": mean_eer,
        "nested_cv_std_eer": std_eer,
        "baseline_eer": config["anchors"]["baseline_eer"],
        "nested_cv_mean_below_baseline": bool(mean_eer is not None and mean_eer < float(config["anchors"]["baseline_eer"])),
        "used_for_final_config_selection": False,
        "diagnostic_only": True,
    }
    _write_csv(
        root / "results" / "nested_cv_fold_details.csv",
        details,
        [
            "fold",
            "heldout_fingers",
            "inner_num_pairs",
            "outer_num_pairs",
            "selected_source_id",
            "selected_method",
            "selected_w_max",
            "selected_dims_used",
            "inner_eer",
            "inner_auc",
            "inner_threshold",
            "outer_eer",
            "outer_auc",
            "outer_FAR_at_inner_threshold",
            "outer_FRR_at_inner_threshold",
            "diagnostic_only",
            "used_for_final_config_selection",
        ],
    )
    _write_csv(
        root / "results" / "nested_cv_summary.csv",
        [summary],
        [
            "nested_cv_mode",
            "num_folds",
            "nested_cv_mean_eer",
            "nested_cv_std_eer",
            "baseline_eer",
            "nested_cv_mean_below_baseline",
            "used_for_final_config_selection",
            "diagnostic_only",
        ],
    )
    return summary
