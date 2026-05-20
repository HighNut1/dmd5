from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate_config import distribution_summary, eval_at_threshold, roc_metrics_from_distances
from .embedding_loader import LoadedSource
from .fa_fr_analysis import classify_errors, transition_counts
from .pair_builder import PairTable, build_all_pairs_for_indices
from .weighted_distance import compute_scores_for_pairs, load_weight_json, write_score_csv


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _baseline_row(root: Path, source_id: str) -> dict[str, Any]:
    with (root / "results" / "weight_config_inventory.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["source_id"] == source_id and row["formula_type"] == "baseline":
                return row
    raise FileNotFoundError(f"missing baseline weight config for {source_id}")


def _load_weights(path: str | Path) -> np.ndarray:
    return np.asarray(load_weight_json(path)["weights"], dtype=np.float32)


def evaluate_final_test(
    config: dict[str, Any],
    sources: dict[str, LoadedSource],
    final_pairs: PairTable,
    selected_config: dict[str, Any],
    final_indices: list[int],
) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    source = sources[selected_config["source_id"]]
    candidate_weights = _load_weights(selected_config["weight_json"])
    candidate_dist, candidate_sum, candidate_meta = compute_scores_for_pairs(source, final_pairs, candidate_weights, config, True)
    candidate_score_csv = root / "cache" / f"scores_final_test_{selected_config['source_id']}__{selected_config['weight_config_id']}.csv"
    write_score_csv(candidate_score_csv, final_pairs, candidate_dist, candidate_sum, selected_config["source_id"], selected_config["weight_config_id"], int(selected_config["effective_dim"]))

    baseline_config = _baseline_row(root, "R0_DataHub_Replay")
    baseline_weights = _load_weights(baseline_config["weight_json"])
    baseline_dist, baseline_sum, _baseline_meta = compute_scores_for_pairs(sources["R0_DataHub_Replay"], final_pairs, baseline_weights, config, True)
    baseline_score_csv = root / "cache" / f"scores_final_test_R0_DataHub_Replay__{baseline_config['weight_config_id']}.csv"
    write_score_csv(baseline_score_csv, final_pairs, baseline_dist, baseline_sum, "R0_DataHub_Replay", baseline_config["weight_config_id"], int(float(baseline_config["effective_dim"])))

    labels = final_pairs.label
    final_metrics = roc_metrics_from_distances(candidate_dist, labels)
    threshold = float(selected_config["threshold"])
    threshold_metrics = eval_at_threshold(candidate_dist, labels, threshold)
    dist_summary = distribution_summary(candidate_dist, labels)
    all_pairs = build_all_pairs_for_indices(source, final_indices)
    all_dist, _all_sum, _all_meta = compute_scores_for_pairs(source, all_pairs, candidate_weights, config, True)
    all_metrics = roc_metrics_from_distances(all_dist, all_pairs.label)
    all_summary = distribution_summary(all_dist, all_pairs.label)
    overlap_proxy = None
    if all_summary["genuine_p95"] is not None and all_summary["impostor_p5"] is not None:
        overlap_proxy = float(all_summary["genuine_p95"] - all_summary["impostor_p5"])

    baseline_metrics = roc_metrics_from_distances(baseline_dist, labels)
    baseline_threshold = float(baseline_metrics["threshold"])
    cand_fa, cand_fr, cand_errors = classify_errors(candidate_dist, labels, threshold)
    base_fa, base_fr, base_errors = classify_errors(baseline_dist, labels, baseline_threshold)
    transitions = transition_counts(cand_errors, base_errors, labels)
    anchors = config["anchors"]
    row = {
        "source_id": selected_config["source_id"],
        "weight_config_id": selected_config["weight_config_id"],
        "formula_type": selected_config["formula_type"],
        "formula": selected_config["formula"],
        "final_test_eer": final_metrics["EER"],
        "final_test_auc": final_metrics["AUC"],
        "threshold": threshold,
        "threshold_source": selected_config["threshold_source"],
        **threshold_metrics,
        **dist_summary,
        "allpairs_eer": all_metrics["EER"],
        "allpairs_auc": all_metrics["AUC"],
        "overlap_proxy": overlap_proxy,
        "FA_count": int(np.sum(cand_fa)),
        "FR_count": int(np.sum(cand_fr)),
        **transitions,
        "effective_dim": int(selected_config["effective_dim"]),
        "nonzero_weight_count": int(selected_config["nonzero_weight_count"]),
        "weight_mean": float(selected_config["weight_mean"]),
        "weight_std": float(selected_config["weight_std"]),
        "final_d4_reference_hard_baseline_eer": anchors["baseline_eer"],
        "r0_datahub_replay_eer": anchors["r0_replay_eer"],
        "r0_diagnostic_weighted_eer": anchors["r0_weighted_selected_diagnostic_eer"],
        "ofg_g2_hard_final_d4_eer": anchors["ofg_g2_hard_final_d4_eer"],
        "weighted_test_sweep_best": anchors["diagnostic_weighted_best"],
        "confidence_weighted_calibrated_final": anchors["calibrated_weighted_final"],
        "ternary_diagnostic_best": anchors["diagnostic_ternary_best"],
        "candidate_score_csv": str(candidate_score_csv),
        "baseline_pair_score_csv": str(baseline_score_csv),
        "final_test_used_for_config_selection": False,
    }
    fields = [
        "source_id", "weight_config_id", "formula_type", "formula", "final_test_eer", "final_test_auc", "threshold",
        "threshold_source", "FAR_at_threshold", "FRR_at_threshold", "genuine_mean", "genuine_std", "impostor_mean",
        "impostor_std", "gap", "genuine_p90", "genuine_p95", "impostor_p1", "impostor_p5", "impostor_p10",
        "num_genuine", "num_impostor", "allpairs_eer", "allpairs_auc", "overlap_proxy", "FA_count", "FR_count",
        "corrected_FA_count", "new_FA_count", "corrected_FR_count", "new_FR_count", "net_error_change",
        "effective_dim", "nonzero_weight_count", "weight_mean", "weight_std", "final_d4_reference_hard_baseline_eer",
        "r0_datahub_replay_eer", "r0_diagnostic_weighted_eer", "ofg_g2_hard_final_d4_eer", "weighted_test_sweep_best",
        "confidence_weighted_calibrated_final", "ternary_diagnostic_best", "candidate_score_csv", "baseline_pair_score_csv",
        "final_test_used_for_config_selection",
    ]
    _write_csv(root / "results" / "final_test_eval.csv", [row], fields)
    error_rows: list[dict[str, Any]] = []
    for i, pair_id in enumerate(final_pairs.pair_id):
        if cand_errors[i] and not base_errors[i]:
            transition = "new_error"
        elif base_errors[i] and not cand_errors[i]:
            transition = "corrected_error"
        elif cand_errors[i] and base_errors[i]:
            transition = "shared_error"
        else:
            transition = "shared_correct"
        error_rows.append(
            {
                "pair_id": str(pair_id),
                "label": int(labels[i]),
                "left_finger_id": str(final_pairs.left_finger_id[i]),
                "right_finger_id": str(final_pairs.right_finger_id[i]),
                "candidate_distance": float(candidate_dist[i]),
                "baseline_distance": float(baseline_dist[i]),
                "candidate_error": bool(cand_errors[i]),
                "baseline_error": bool(base_errors[i]),
                "candidate_FA": bool(cand_fa[i]),
                "candidate_FR": bool(cand_fr[i]),
                "baseline_FA": bool(base_fa[i]),
                "baseline_FR": bool(base_fr[i]),
                "transition": transition,
            }
        )
    _write_csv(
        root / "results" / "final_test_pair_errors.csv",
        error_rows,
        [
            "pair_id", "label", "left_finger_id", "right_finger_id", "candidate_distance", "baseline_distance",
            "candidate_error", "baseline_error", "candidate_FA", "candidate_FR", "baseline_FA", "baseline_FR", "transition",
        ],
    )
    return row

