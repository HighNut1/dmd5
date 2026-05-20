from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate_config import distribution_summary, eval_at_threshold, roc_metrics_from_distances
from .embedding_loader import LoadedSource
from .fa_fr_analysis import classify_errors, transition_counts
from .pair_builder import PairTable, build_all_pairs_for_indices
from .weighted_distance import compute_scores_for_pairs, load_score_file


def _bool(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def _find_score(rows: list[dict[str, Any]], source_id: str, method: str, w_max: Any, selected: bool) -> str:
    target_w = str(w_max)
    for row in rows:
        if row.get("split") != "final_test":
            continue
        if row.get("source_id") != source_id or row.get("method") != method:
            continue
        if _bool(row.get("selected_dims_used")) != bool(selected):
            continue
        if str(row.get("w_max", "")) == target_w:
            return str(row["score_csv"])
    raise FileNotFoundError(f"missing final score for {source_id} {method} w={target_w} selected={selected}")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def evaluate_final_test(
    config: dict[str, Any],
    sources: dict[str, LoadedSource],
    final_pairs: PairTable,
    selected_config: dict[str, Any],
    final_score_rows: list[dict[str, Any]],
    final_indices: list[int],
) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    candidate_score = _find_score(
        final_score_rows,
        selected_config["source_id"],
        selected_config["method"],
        selected_config["w_max"],
        bool(selected_config["selected_dims_used"]),
    )
    cand_dist, labels, pair_ids = load_score_file(candidate_score)
    protocol_metrics = roc_metrics_from_distances(cand_dist, labels)
    threshold = float(selected_config["threshold"])
    threshold_metrics = eval_at_threshold(cand_dist, labels, threshold)
    dist_summary = distribution_summary(cand_dist, labels)
    selected_spec = {
        "source_id": selected_config["source_id"],
        "method": selected_config["method"],
        "w_max": selected_config["w_max"],
        "selected_dims_used": bool(selected_config["selected_dims_used"]),
        "selected_resource_mode": selected_config.get("selected_resource_mode", ""),
    }
    all_pairs = build_all_pairs_for_indices(sources[selected_config["source_id"]], final_indices)
    all_dist, _all_weights, _all_meta = compute_scores_for_pairs(sources[selected_config["source_id"]], all_pairs, selected_spec, config)
    all_metrics = roc_metrics_from_distances(all_dist, all_pairs.label)
    all_summary = distribution_summary(all_dist, all_pairs.label)
    overlap_proxy = None
    if all_summary["genuine_p95"] is not None and all_summary["impostor_p5"] is not None:
        overlap_proxy = float(all_summary["genuine_p95"] - all_summary["impostor_p5"])
    try:
        baseline_score = _find_score(final_score_rows, "R0_DataHub_Replay", "hard_hamming_selected", "", True)
    except FileNotFoundError:
        baseline_score = _find_score(final_score_rows, "R0_DataHub_Replay", "hard_hamming_selected", "", False)
    base_dist, base_labels, _base_pair_ids = load_score_file(baseline_score)
    base_metrics = roc_metrics_from_distances(base_dist, base_labels)
    base_threshold = float(base_metrics["threshold"])
    cand_fa, cand_fr, cand_errors = classify_errors(cand_dist, labels, threshold)
    base_fa, base_fr, base_errors = classify_errors(base_dist, labels, base_threshold)
    transitions = transition_counts(cand_errors, base_errors, labels)
    row = {
        "source_id": selected_config["source_id"],
        "method": selected_config["method"],
        "w_max": selected_config["w_max"],
        "selected_dims_used": bool(selected_config["selected_dims_used"]),
        "final_test_eer": protocol_metrics["EER"],
        "final_test_auc": protocol_metrics["AUC"],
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
        "baseline_r0_hard_final_d4_eer": config["anchors"]["baseline_eer"],
        "baseline_r0_weighted_selected_diagnostic_eer": config["anchors"]["r0_weighted_selected_diagnostic_eer"],
        "baseline_ofg_g2_hard_final_d4_eer": config["anchors"]["ofg_g2_hard_final_d4_eer"],
        "diagnostic_best_eer": config["anchors"]["no_binarization_diagnostic_best_eer"],
        "candidate_score_csv": candidate_score,
        "baseline_pair_score_csv": baseline_score,
        "final_test_used_for_config_selection": False,
    }
    fields = [
        "source_id",
        "method",
        "w_max",
        "selected_dims_used",
        "final_test_eer",
        "final_test_auc",
        "threshold",
        "threshold_source",
        "FAR_at_threshold",
        "FRR_at_threshold",
        "genuine_mean",
        "genuine_std",
        "impostor_mean",
        "impostor_std",
        "gap",
        "genuine_p90",
        "genuine_p95",
        "impostor_p1",
        "impostor_p5",
        "impostor_p10",
        "num_genuine",
        "num_impostor",
        "allpairs_eer",
        "allpairs_auc",
        "overlap_proxy",
        "FA_count",
        "FR_count",
        "corrected_FA_count",
        "new_FA_count",
        "corrected_FR_count",
        "new_FR_count",
        "net_error_change",
        "baseline_r0_hard_final_d4_eer",
        "baseline_r0_weighted_selected_diagnostic_eer",
        "baseline_ofg_g2_hard_final_d4_eer",
        "diagnostic_best_eer",
        "candidate_score_csv",
        "baseline_pair_score_csv",
        "final_test_used_for_config_selection",
    ]
    _write_csv(root / "results" / "final_test_eval.csv", [row], fields)
    error_rows = []
    for i, pair_id in enumerate(pair_ids):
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
                "pair_id": pair_id,
                "label": int(labels[i]),
                "candidate_distance": float(cand_dist[i]),
                "baseline_distance": float(base_dist[i]),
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
            "pair_id",
            "label",
            "candidate_distance",
            "baseline_distance",
            "candidate_error",
            "baseline_error",
            "candidate_FA",
            "candidate_FR",
            "baseline_FA",
            "baseline_FR",
            "transition",
        ],
    )
    return row
