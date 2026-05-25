"""Dimension reliability audit using calibration/validation only."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, load_npz, pair_indices, pair_rows, selected_dims, summary, transform_z, write_csv, write_json


def _norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _pair_metrics(z: np.ndarray, pairs: list[dict[str, str]]) -> dict[str, np.ndarray]:
    left, right = pair_indices(pairs)
    labels = np.asarray([int(p["label"]) for p in pairs], dtype=np.int8)
    sign_l = np.sign(z[left])
    sign_r = np.sign(z[right])
    gen = labels == 1
    imp = labels == 0
    gen_stability = np.mean(sign_l[gen] == sign_r[gen], axis=0) if np.any(gen) else np.zeros(z.shape[1])
    imp_separation = np.mean(sign_l[imp] != sign_r[imp], axis=0) if np.any(imp) else np.zeros(z.shape[1])
    gen_soft_diff = np.mean(np.abs(np.tanh(10 * z[left][gen]) - np.tanh(10 * z[right][gen])), axis=0) if np.any(gen) else np.ones(z.shape[1])
    return {
        "genuine_sign_stability": gen_stability,
        "impostor_sign_separation": imp_separation,
        "genuine_soft_consistency": 1.0 / (1.0 + gen_soft_diff),
    }


def run() -> dict[str, Any]:
    data = load_npz()
    z = data["z"].astype(np.float32)
    cal_idx = np.where(data["split"] == "calibration")[0]
    val_idx = np.where(data["split"] == "validation")[0]
    cal_pairs = pair_rows("calibration")
    val_pairs = pair_rows("validation")
    cal_metrics = _pair_metrics(z, cal_pairs)
    val_metrics = _pair_metrics(z, val_pairs)
    active_cal = np.abs(z[cal_idx]) >= 0.02
    active_val = np.abs(z[val_idx]) >= 0.02
    active_rate = active_cal.mean(axis=0)
    active_stability = 1.0 - np.abs(active_cal.mean(axis=0) - active_val.mean(axis=0))
    abs_margin = np.mean(np.abs(z[cal_idx]), axis=0)
    domain_stability = 1.0 / (
        1.0
        + np.abs(z[cal_idx].mean(axis=0) - z[val_idx].mean(axis=0))
        + np.abs(z[cal_idx].std(axis=0) - z[val_idx].std(axis=0))
    )
    reliability = (
        0.25 * _norm01(cal_metrics["genuine_sign_stability"])
        + 0.20 * _norm01(cal_metrics["genuine_soft_consistency"])
        + 0.20 * _norm01(cal_metrics["impostor_sign_separation"])
        + 0.15 * _norm01(active_stability)
        + 0.10 * _norm01(abs_margin)
        + 0.10 * _norm01(domain_stability)
    )
    selected = np.zeros(1024, dtype=bool)
    selected[selected_dims()] = True
    val_target = val_metrics["genuine_sign_stability"] + val_metrics["impostor_sign_separation"]
    corr = float(np.corrcoef(reliability, val_target)[0, 1]) if np.std(reliability) > 0 and np.std(val_target) > 0 else 0.0
    rows = []
    for dim in range(1024):
        rows.append(
            {
                "dim": dim,
                "selected_dim": bool(selected[dim]),
                "genuine_sign_stability": float(cal_metrics["genuine_sign_stability"][dim]),
                "genuine_soft_consistency": float(cal_metrics["genuine_soft_consistency"][dim]),
                "impostor_sign_separation": float(cal_metrics["impostor_sign_separation"][dim]),
                "active_rate": float(active_rate[dim]),
                "active_stability": float(active_stability[dim]),
                "abs_z_margin": float(abs_margin[dim]),
                "domain_stability_cal_vs_val": float(domain_stability[dim]),
                "validation_reliability_target": float(val_target[dim]),
                "reliability_score": float(reliability[dim]),
            }
        )
    fieldnames = list(rows[0].keys())
    write_csv(ROOT / "results/dim_reliability_table.csv", rows, fieldnames)
    write_csv(ROOT / "figures_data/dim_reliability_plot_data.csv", rows, fieldnames)
    payload: dict[str, Any] = {
        "reliability_fit_data": "DB1 calibration only, validation used for correlation check",
        "DB1_final_used_for_reliability": False,
        "DB2_accessed": False,
        "reliability_validation_correlation": corr,
        "selected_reliability": summary(reliability[selected]),
        "nonselected_reliability": summary(reliability[~selected]),
        "top10_dims": [int(x) for x in np.argsort(reliability)[-10:][::-1]],
    }
    write_json(ROOT / "results/dim_reliability_summary.json", payload)
    return payload
