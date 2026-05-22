from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .io import load_znorm
from .metrics import eer_threshold, far_frr_at


def _ci(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def run_bootstrap_stability(threshold: float, *, n_bootstrap: int = 1000, seed: int = 20260521) -> dict[str, Any]:
    final = load_znorm("final_test")
    scores = final["score"].to_numpy(float)
    labels = final["label"].to_numpy(int)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    n = len(final)
    for idx in range(int(n_bootstrap)):
        sample = rng.integers(0, n, size=n)
        s = scores[sample]
        y = labels[sample]
        far, frr = far_frr_at(s, y, threshold)
        eer, _, _, _ = eer_threshold(s, y)
        rows.append({"bootstrap_index": idx, "final_far": far, "final_frr": frr, "final_balanced_error": (far + frr) * 0.5, "final_far_frr_gap": abs(far - frr), "eer_reference": eer})
    arr = {key: np.asarray([row[key] for row in rows], dtype=float) for key in ("final_far", "final_frr", "final_balanced_error", "final_far_frr_gap", "eer_reference")}
    payload = {
        "bootstrap_n": int(n_bootstrap),
        "seed": seed,
        "balanced_CI95": _ci(arr["final_balanced_error"]),
        "FAR_CI95": _ci(arr["final_far"]),
        "FRR_CI95": _ci(arr["final_frr"]),
        "gap_CI95": _ci(arr["final_far_frr_gap"]),
        "EER_CI95": _ci(arr["eer_reference"]),
        "median_balanced": float(np.median(arr["final_balanced_error"])),
        "p_pass": float(np.mean((arr["final_balanced_error"] <= 0.08) & (arr["final_far"] <= 0.08) & (arr["final_frr"] <= 0.20) & (arr["final_far_frr_gap"] <= 0.12))),
    }
    payload["bootstrap_stability_pass"] = bool(payload["balanced_CI95"][1] <= 0.10 and payload["FAR_CI95"][1] <= 0.12 and payload["FRR_CI95"][1] <= 0.15 and payload["median_balanced"] <= 0.08)
    write_csv(RESULTS_DIR / "bootstrap_stability.csv", rows)
    write_json(RESULTS_DIR / "bootstrap_stability.json", payload)
    return payload
