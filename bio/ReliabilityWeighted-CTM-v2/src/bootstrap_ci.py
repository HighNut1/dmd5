from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate_config import roc_metrics_from_distances
from .weighted_distance import load_score_file


def run_bootstrap_ci(config: dict[str, Any], candidate_score_csv: str, baseline_score_csv: str) -> dict[str, Any]:
    iterations = int(config.get("bootstrap_iterations", 500))
    seed = int(config.get("random_seed", 20260520)) + 101
    rng = np.random.default_rng(seed)
    cand_dist, labels, _ = load_score_file(candidate_score_csv)
    base_dist, base_labels, _ = load_score_file(baseline_score_csv)
    if len(labels) != len(base_labels) or not np.array_equal(labels, base_labels):
        raise ValueError("candidate and baseline bootstrap labels are not aligned")
    improvements: list[float] = []
    n = len(labels)
    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        if np.unique(labels[idx]).size < 2:
            continue
        cand = roc_metrics_from_distances(cand_dist[idx], labels[idx])["EER"]
        base = roc_metrics_from_distances(base_dist[idx], labels[idx])["EER"]
        if cand is None or base is None:
            continue
        improvements.append(float(base) - float(cand))
    arr = np.asarray(improvements, dtype=np.float64)
    payload = {
        "bootstrap_mode": config.get("bootstrap_mode", "pair"),
        "iterations_requested": iterations,
        "iterations_valid": int(arr.size),
        "mean_improvement": float(np.mean(arr)) if arr.size else None,
        "ci95_low": float(np.percentile(arr, 2.5)) if arr.size else None,
        "ci95_high": float(np.percentile(arr, 97.5)) if arr.size else None,
        "p_improve": float(np.mean(arr > 0.0)) if arr.size else None,
        "statistically_stable": bool(arr.size and np.mean(arr > 0.0) > 0.6 and np.percentile(arr, 2.5) > 0.0),
        "candidate_score_csv": candidate_score_csv,
        "baseline_score_csv": baseline_score_csv,
        "diagnostic_only": True,
    }
    path = Path(config["experiment_root"]) / "results" / "bootstrap_ci.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload

