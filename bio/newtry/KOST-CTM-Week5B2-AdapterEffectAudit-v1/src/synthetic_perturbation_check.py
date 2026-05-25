"""Diagnostic perturbation sensitivity check for KOST adapter/evaluator."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, WEEK5B, eer_from_distances, far_frr_balanced, pair_distances, read_csv_dicts, threshold_at_far, write_csv, write_json


def _eval_variant(name: str, z: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    dims = np.arange(int(config.get("selected_dims_count", 768)))
    cal = read_csv_dicts(BIO_ROOT / config["db1_pair_tables"]["calibration"])
    val = read_csv_dicts(BIO_ROOT / config["db1_pair_tables"]["validation"])
    final = read_csv_dicts(BIO_ROOT / config["db1_pair_tables"]["final_test"])
    cal_d, cal_y = pair_distances(z, cal, dims)
    val_d, val_y = pair_distances(z, val, dims)
    fin_d, fin_y = pair_distances(z, final, dims)
    dev_d = np.concatenate([cal_d, val_d])
    dev_y = np.concatenate([cal_y, val_y])
    threshold = threshold_at_far(dev_d, dev_y, 0.010)
    dev_eer, _ = eer_from_distances(dev_d, dev_y)
    fin_eer, _ = eer_from_distances(fin_d, fin_y)
    far, frr, bal = far_frr_balanced(fin_d, fin_y, threshold)
    return {"variant": name, "dev_eer": dev_eer, "threshold": threshold, "db1_diag_eer": fin_eer, "db1_diag_far": far, "db1_diag_frr": frr, "db1_diag_balanced": bal, "final_score_mean": float(np.mean(fin_d))}


def run(config: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(20260523)
    g0_npz = np.load(WEEK5B / "embeddings/G0_no_train_replay_db1_embeddings.npz", allow_pickle=True)
    base = g0_npz["prebinary_z"].astype(np.float32)
    dims = np.arange(int(config.get("selected_dims_count", 768)))
    variants = {"G0": base.copy()}
    noise = np.zeros_like(base)
    noise[:, dims] = rng.normal(0, 1e-3, size=(base.shape[0], len(dims))).astype(np.float32)
    variants["P1_small_noise_selected"] = base + noise
    flip = base.copy()
    n_flip = max(1, int(0.01 * len(dims)))
    flip_dims = dims[:n_flip]
    flip[:, flip_dims] *= -1.0
    variants["P2_flip_1pct_selected"] = flip
    scale = base.copy()
    scale[:, dims] *= 1.05
    variants["P3_scale_selected_1p05"] = scale
    rows = [_eval_variant(k, v, config) for k, v in variants.items()]
    base_row = rows[0]
    for r in rows:
        r["score_mean_diff_vs_G0"] = float(r["final_score_mean"] - base_row["final_score_mean"])
        r["metric_diff_vs_G0"] = float(r["db1_diag_eer"] - base_row["db1_diag_eer"])
        r["diagnostic_only"] = True
        r["not_a_candidate"] = True
        r["DB2_accessed"] = False
    changed_scores = any(abs(r["score_mean_diff_vs_G0"]) > 1e-9 for r in rows[1:])
    changed_metrics = any(abs(r["metric_diff_vs_G0"]) > 0 for r in rows[1:])
    pass_flag = bool(changed_scores or changed_metrics)
    write_csv(ROOT / "results/synthetic_perturbation_check.csv", rows, ["variant", "dev_eer", "threshold", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "final_score_mean", "score_mean_diff_vs_G0", "metric_diff_vs_G0", "diagnostic_only", "not_a_candidate", "DB2_accessed"])
    payload = {
        "rows": rows,
        "perturbation_changed_scores": changed_scores,
        "perturbation_changed_metrics": changed_metrics,
        "evaluator_sensitivity_pass": pass_flag,
        "diagnostic_only": True,
        "not_a_candidate": True,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/synthetic_perturbation_check.json", payload)
    return payload
