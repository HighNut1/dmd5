from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate_config import distribution_summary, eval_at_threshold, roc_metrics_from_distances
from .embedding_loader import LoadedSource
from .fa_fr_analysis import classify_errors, transition_counts
from .pair_builder import PairTable, build_all_pairs_for_indices
from .ternary_distance import compute_hard_hamming_scores, compute_ternary_scores, write_score_csv


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _slug_tau(tau: float) -> str:
    return str(tau).replace(".", "p")


def evaluate_final_test(
    config: dict[str, Any],
    sources: dict[str, LoadedSource],
    final_pairs: PairTable,
    selected_config: dict[str, Any],
    final_indices: list[int],
) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    selected_cache: dict[tuple[str, str], Any] = {}
    source = sources[selected_config["source_id"]]
    tau = float(selected_config["tau"])
    minbits = int(selected_config["min_effective_bits"])
    dim_mode = str(selected_config["dim_mode"])
    cand_dist, cand_eff, cand_invalid, cand_meta = compute_ternary_scores(source, final_pairs, tau, minbits, dim_mode, config, selected_cache)
    candidate_score_csv = root / "cache" / f"scores_final_test_{selected_config['source_id']}_tau{_slug_tau(tau)}_min{minbits}_{dim_mode}.csv"
    write_score_csv(candidate_score_csv, final_pairs, cand_dist, selected_config["source_id"], tau, minbits, dim_mode, cand_eff, cand_invalid)

    baseline_dim_mode = "selected_finald4" if bool(config.get("selected_dims_available", True)) else "full1024"
    base_dist, _base_meta = compute_hard_hamming_scores(sources["R0_DataHub_Replay"], final_pairs, baseline_dim_mode, config, selected_cache)
    baseline_score_csv = root / "cache" / f"scores_final_test_R0_DataHub_Replay_hard_hamming_{baseline_dim_mode}.csv"
    write_score_csv(baseline_score_csv, final_pairs, base_dist, "R0_DataHub_Replay", "hard", "", baseline_dim_mode)

    labels = final_pairs.label
    final_metrics = roc_metrics_from_distances(cand_dist, labels)
    threshold = float(selected_config["threshold"])
    threshold_metrics = eval_at_threshold(cand_dist, labels, threshold)
    dist_summary = distribution_summary(cand_dist, labels)
    all_pairs = build_all_pairs_for_indices(source, final_indices)
    all_dist, all_eff, all_invalid, all_meta = compute_ternary_scores(source, all_pairs, tau, minbits, dim_mode, config, selected_cache)
    all_metrics = roc_metrics_from_distances(all_dist, all_pairs.label)
    all_summary = distribution_summary(all_dist, all_pairs.label)
    overlap_proxy = None
    if all_summary["genuine_p95"] is not None and all_summary["impostor_p5"] is not None:
        overlap_proxy = float(all_summary["genuine_p95"] - all_summary["impostor_p5"])
    base_metrics = roc_metrics_from_distances(base_dist, labels)
    base_threshold = float(base_metrics["threshold"])
    cand_fa, cand_fr, cand_errors = classify_errors(cand_dist, labels, threshold)
    base_fa, base_fr, base_errors = classify_errors(base_dist, labels, base_threshold)
    transitions = transition_counts(cand_errors, base_errors, labels)
    anchors = config["anchors"]
    row = {
        "source_id": selected_config["source_id"],
        "tau": tau,
        "min_effective_bits": minbits,
        "dim_mode": dim_mode,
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
        "effective_bits_mean": cand_meta["effective_bits_mean"],
        "effective_bits_p5": cand_meta["effective_bits_p5"],
        "invalid_pair_ratio": cand_meta["invalid_pair_ratio"],
        "zero_ratio": cand_meta["zero_ratio"],
        "allpairs_effective_bits_mean": all_meta["effective_bits_mean"],
        "allpairs_invalid_pair_ratio": all_meta["invalid_pair_ratio"],
        "final_d4_reference_hard_baseline_eer": anchors["baseline_eer"],
        "r0_datahub_replay_eer": anchors["r0_replay_eer"],
        "ternary_diagnostic_best": anchors["diagnostic_ternary_best"],
        "confidence_weighted_diagnostic_best": anchors["diagnostic_weighted_best"],
        "confidence_weighted_calibrated_final": anchors["confidence_weighted_calibrated_final"],
        "reliability_weighted_v2_final": anchors["reliability_weighted_v2_final"],
        "candidate_score_csv": str(candidate_score_csv),
        "baseline_pair_score_csv": str(baseline_score_csv),
        "final_test_used_for_config_selection": False,
    }
    fields = [
        "source_id", "tau", "min_effective_bits", "dim_mode", "final_test_eer", "final_test_auc", "threshold",
        "threshold_source", "FAR_at_threshold", "FRR_at_threshold", "genuine_mean", "genuine_std", "impostor_mean",
        "impostor_std", "gap", "genuine_p90", "genuine_p95", "impostor_p1", "impostor_p5", "impostor_p10",
        "num_genuine", "num_impostor", "allpairs_eer", "allpairs_auc", "overlap_proxy", "FA_count", "FR_count",
        "corrected_FA_count", "new_FA_count", "corrected_FR_count", "new_FR_count", "net_error_change",
        "effective_bits_mean", "effective_bits_p5", "invalid_pair_ratio", "zero_ratio", "allpairs_effective_bits_mean",
        "allpairs_invalid_pair_ratio", "final_d4_reference_hard_baseline_eer", "r0_datahub_replay_eer",
        "ternary_diagnostic_best", "confidence_weighted_diagnostic_best", "confidence_weighted_calibrated_final",
        "reliability_weighted_v2_final", "candidate_score_csv", "baseline_pair_score_csv", "final_test_used_for_config_selection",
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
                "candidate_distance": float(cand_dist[i]),
                "baseline_distance": float(base_dist[i]),
                "effective_bits": int(cand_eff[i]),
                "invalid_pair": bool(cand_invalid[i]),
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
            "effective_bits", "invalid_pair", "candidate_error", "baseline_error", "candidate_FA", "candidate_FR",
            "baseline_FA", "baseline_FR", "transition",
        ],
    )
    return row

