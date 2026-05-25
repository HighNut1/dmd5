"""Pre-registered global/local hybrid evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ROOT, eer_from_scores, far_frr_balanced, read_csv_dicts, robust_location_scale, robust_z, write_csv, write_json
from .local_score_builder import LOCAL_SCORE_NAMES


def _rows_to_arrays(rows: list[dict[str, str]], score: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    scores: list[float] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    for row in rows:
        try:
            x = float(row.get(score, "nan"))
        except ValueError:
            continue
        if not math.isfinite(x):
            continue
        scores.append(x)
        labels.append(int(float(row.get("label", 0))))
        pair_ids.append(row.get("pair_id", ""))
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int8), pair_ids


def _candidate_arrays(
    rows: list[dict[str, str]],
    local_score: str,
    norm: dict[str, tuple[float, float]],
    local_weight: float,
    global_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    vals: list[float] = []
    labels: list[int] = []
    for row in rows:
        try:
            local = float(row.get(local_score, "nan"))
            global_score = float(row.get("global_KOST", "nan"))
        except ValueError:
            continue
        if not (math.isfinite(local) and math.isfinite(global_score)):
            continue
        lz = robust_z(np.asarray([local]), *norm[local_score])[0]
        gz = robust_z(np.asarray([global_score]), *norm["global_KOST"])[0]
        vals.append(float(local_weight * lz + global_weight * gz))
        labels.append(int(float(row.get("label", 0))))
    return np.asarray(vals, dtype=np.float64), np.asarray(labels, dtype=np.int8)


def _eval_candidate(dev_scores: np.ndarray, dev_labels: np.ndarray, final_scores: np.ndarray, final_labels: np.ndarray) -> dict[str, float]:
    dev_eer, threshold = eer_from_scores(dev_scores, dev_labels)
    far, frr, bal = far_frr_balanced(dev_scores, dev_labels, threshold)
    final_eer, _ = eer_from_scores(final_scores, final_labels)
    f_far, f_frr, f_bal = far_frr_balanced(final_scores, final_labels, threshold)
    return {
        "dev_eer": dev_eer,
        "dev_far": far,
        "dev_frr": frr,
        "dev_balanced": bal,
        "dev_threshold": threshold,
        "db1_diag_eer": final_eer,
        "db1_diag_far": f_far,
        "db1_diag_frr": f_frr,
        "db1_diag_balanced": f_bal,
    }


def _best_local(dev_rows: list[dict[str, Any]]) -> str | None:
    candidates = [r for r in dev_rows if str(r.get("score_name", "")).startswith("S")]
    stable = [r for r in candidates if str(r.get("stable")).lower() == "true" or r.get("stable") is True]
    pool = stable or candidates
    if not pool:
        return None
    pool = [r for r in pool if math.isfinite(float(r.get("dev_balanced", math.nan)))]
    if not pool:
        return None
    return str(min(pool, key=lambda r: float(r["dev_balanced"]))["score_name"])


def run(config: dict[str, Any], dev_rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    dev_rows = dev_rows or read_csv_dicts(ROOT / "results/week6a_dev_eval_summary.csv")
    local_score = _best_local(dev_rows)
    cal = read_csv_dicts(ROOT / "local_scores/local_scores_calibration.csv")
    val = read_csv_dicts(ROOT / "local_scores/local_scores_validation.csv")
    final = read_csv_dicts(ROOT / "local_scores/local_scores_final_diagnostic.csv")
    dev = cal + val

    out: list[dict[str, Any]] = []
    if local_score is None:
        write_csv(ROOT / "results/global_local_hybrid_eval_summary.csv", out, ["score_name"])
        write_json(ROOT / "results/global_local_hybrid_selection.json", {"selected_local_score": None})
        return out

    norm: dict[str, tuple[float, float]] = {}
    for score in [local_score, "global_KOST"]:
        vals = []
        for row in dev:
            try:
                x = float(row.get(score, "nan"))
            except ValueError:
                x = math.nan
            if math.isfinite(x):
                vals.append(x)
        norm[score] = robust_location_scale(np.asarray(vals, dtype=np.float64))

    base_dev, base_labels, _ = _rows_to_arrays(dev, "global_KOST")
    base_final, base_final_labels, _ = _rows_to_arrays(final, "global_KOST")
    baseline = _eval_candidate(base_dev, base_labels, base_final, base_final_labels)
    baseline_final_eer = baseline["db1_diag_eer"]
    out.append(
        {
            "score_name": "global_only",
            "local_score_name": "",
            **baseline,
            "improvement_vs_global": 0.0,
            "selection_basis": "baseline",
        }
    )

    candidates = [
        ("best_local_only", 1.0, 0.0),
        ("hybrid_50_50", 0.5, 0.5),
        ("hybrid_30local_70global", 0.3, 0.7),
        ("hybrid_70local_30global", 0.7, 0.3),
    ]
    for name, lw, gw in candidates:
        ds, dl = _candidate_arrays(dev, local_score, norm, local_weight=lw, global_weight=gw)
        fs, fl = _candidate_arrays(final, local_score, norm, local_weight=lw, global_weight=gw)
        metrics = _eval_candidate(ds, dl, fs, fl)
        out.append(
            {
                "score_name": name,
                "local_score_name": local_score,
                **metrics,
                "improvement_vs_global": baseline_final_eer - metrics["db1_diag_eer"]
                if math.isfinite(baseline_final_eer) and math.isfinite(metrics["db1_diag_eer"])
                else math.nan,
                "selection_basis": "local_score_selected_by_dev_only; weights_pre_registered",
            }
        )

    fieldnames = [
        "score_name",
        "local_score_name",
        "dev_eer",
        "dev_far",
        "dev_frr",
        "dev_balanced",
        "dev_threshold",
        "db1_diag_eer",
        "db1_diag_far",
        "db1_diag_frr",
        "db1_diag_balanced",
        "improvement_vs_global",
        "selection_basis",
    ]
    write_csv(ROOT / "results/global_local_hybrid_eval_summary.csv", out, fieldnames)
    write_json(
        ROOT / "results/global_local_hybrid_selection.json",
        {
            "selected_local_score": local_score,
            "selection_source": "calibration_validation_dev_only",
            "hybrid_weights": [{"name": n, "local": lw, "global": gw} for n, lw, gw in candidates],
            "normalization_from_dev_only": {k: {"center": v[0], "scale": v[1]} for k, v in norm.items()},
        },
    )
    return out

