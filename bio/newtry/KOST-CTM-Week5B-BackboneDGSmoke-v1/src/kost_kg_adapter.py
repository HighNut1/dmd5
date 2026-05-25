"""Diagnostic KOST-KG adapter for Week5B exported prebinary vectors."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, far_frr_balanced, pair_distances, read_csv_dicts, threshold_at_far, write_csv, write_json


def _score_split(group: str, z: np.ndarray, split: str, pairs: list[dict[str, str]], dims: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dists, labels = pair_distances(z, pairs, dims)
    rows = []
    for row, dist in zip(pairs, dists):
        rows.append(
            {
                "pair_id": row["pair_id"],
                "left_index": row["left_index"],
                "right_index": row["right_index"],
                "label": row["label"],
                "split": split,
                "distance": float(dist),
                "score_type": "diagnostic_kost_compatible_mean_abs_tanh_g768",
            }
        )
    out = ROOT / "results" / group / f"kost_scores_{split}.csv"
    write_csv(out, rows, ["pair_id", "left_index", "right_index", "label", "split", "distance", "score_type"])
    return dists, labels


def run(config: dict[str, Any], export_summary: dict[str, Any]) -> dict[str, Any]:
    dims = np.arange(int(config.get("selected_dims_count", 768)), dtype=np.int64)
    pair_paths = config["db1_pair_tables"]
    pairs = {k: read_csv_dicts(BIO_ROOT / v) for k, v in pair_paths.items()}
    summary_rows = []
    for row in export_summary["rows"]:
        group = row["group"]
        z = np.load(ROOT / row["embedding_path"], allow_pickle=True)["prebinary_z"].astype(np.float32)
        all_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for split in ["calibration", "validation", "final_test", "final_allpairs"]:
            if split in pairs:
                all_scores[split] = _score_split(group, z, split, pairs[split], dims)
        dev_d = np.concatenate([all_scores["calibration"][0], all_scores["validation"][0]])
        dev_y = np.concatenate([all_scores["calibration"][1], all_scores["validation"][1]])
        threshold = threshold_at_far(dev_d, dev_y, target_far=0.010)
        dev_far, dev_frr, dev_bal = far_frr_balanced(dev_d, dev_y, threshold)
        threshold_payload = {
            "group": group,
            "threshold": threshold,
            "target_far": 0.010,
            "fit_source": "DB1 calibration+validation impostor tail only",
            "DB1_final_used_for_threshold": False,
            "selected_dims_count": int(len(dims)),
            "adapter": "diagnostic KOST-compatible H2/KG pathway; wrapper unchanged",
            "dev_FAR": dev_far,
            "dev_FRR": dev_frr,
            "dev_balanced": dev_bal,
        }
        write_json(ROOT / "results" / group / "kost_threshold.json", threshold_payload)
        summary_rows.append({"group": group, "threshold": threshold, "dev_FAR": dev_far, "dev_FRR": dev_frr, "dev_balanced": dev_bal})
    write_csv(ROOT / "results/kost_adapter_summary.csv", summary_rows, ["group", "threshold", "dev_FAR", "dev_FRR", "dev_balanced"])
    return {"rows": summary_rows, "KOST_wrapper_changed": False, "DB2_accessed": False}
