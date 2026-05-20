from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .distance_metrics import all_pairs, compute_distance, protocol_pairs, roc_metrics_from_distances, selected_indices_by_user, summarize_protocol


VERIFICATION_FIELDS = [
    "method_id",
    "source_method_id",
    "source_experiment",
    "source_family",
    "checkpoint_tag",
    "representation_type",
    "beta",
    "tau",
    "w_max",
    "selected_dims_used",
    "selected_resource_mode",
    "effective_dim",
    "average_effective_dim",
    "genuine_mean",
    "genuine_std",
    "impostor_mean",
    "impostor_std",
    "gap",
    "EER",
    "AUC",
    "threshold",
    "FAR_at_EER",
    "FRR_at_EER",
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
    "diagnostic_only",
    "deploy_candidate",
]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    return value


def _eval_one(source: Any, spec: dict[str, Any], config: dict[str, Any], selected_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]]) -> dict[str, Any]:
    z = source.z_test.astype(np.float32, copy=False)
    users = source.user_ids_test.astype(str)
    impressions = source.impression_ids_test.astype(np.int64, copy=False)
    selected_by_user = None
    selected_info = {}
    if bool(spec.get("selected_dims_used")):
        if source.method_id not in selected_cache:
            selected_cache[source.method_id] = selected_indices_by_user(users, config, int(z.shape[1]))
        selected_by_user, selected_info = selected_cache[source.method_id]
    p_left, p_right, p_y = protocol_pairs(users, impressions)
    a_left, a_right, a_y = all_pairs(users)
    distances, avg_dim = compute_distance(z, users, p_left, p_right, spec, selected_by_user=selected_by_user)
    all_distances, _all_avg_dim = compute_distance(z, users, a_left, a_right, spec, selected_by_user=selected_by_user)
    row = {key: spec.get(key, "") for key in ["method_id", "source_method_id", "source_experiment", "source_family", "checkpoint_tag", "representation_type", "beta", "tau", "w_max", "selected_dims_used", "selected_resource_mode", "effective_dim"]}
    row["average_effective_dim"] = float(avg_dim)
    row.update(summarize_protocol(distances, p_y))
    all_roc = roc_metrics_from_distances(all_distances, a_y)
    all_genuine = all_distances[a_y == 1]
    all_impostor = all_distances[a_y == 0]
    row["allpairs_eer"] = all_roc["EER"]
    row["allpairs_auc"] = all_roc["AUC"]
    row["overlap_proxy"] = None
    if all_genuine.size and all_impostor.size:
        row["overlap_proxy"] = float(np.percentile(all_genuine, 95) - np.percentile(all_impostor, 5))
    row["diagnostic_only"] = True
    row["deploy_candidate"] = False
    if selected_info:
        row["selected_G"] = selected_info.get("G")
        row["selected_seed_index"] = selected_info.get("seed_index")
    return row


def evaluate_all_representations(config: dict[str, Any], embeddings: list[Any], specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_source = {item.method_id: item for item in embeddings}
    selected_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs, start=1):
        source = by_source[spec["source_method_id"]]
        row = _eval_one(source, spec, config, selected_cache)
        rows.append(row)
        spec["average_effective_dim"] = row.get("average_effective_dim", spec.get("average_effective_dim"))
    write_csv(Path(config["experiment_root"]) / "results" / "verification_eval.csv", rows, VERIFICATION_FIELDS)
    return rows
